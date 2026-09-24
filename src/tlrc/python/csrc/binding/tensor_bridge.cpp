#include "common.h"

#include "top/selection.h"

#include <chrono>
#include <unordered_map>
#include <unordered_set>

namespace tlrc::python {
namespace {

bool is_dict_like(const py::handle& obj) {
  return obj && !obj.is_none() && PyDict_Check(obj.ptr()) != 0;
}

py::dict borrow_dict(const py::handle& obj) {
  return py::reinterpret_borrow<py::dict>(obj);
}

py::sequence borrow_sequence(const py::handle& obj) {
  return py::reinterpret_borrow<py::sequence>(obj);
}

py::object get_required_entry_field(
    const py::handle& obj,
    const char* key,
    const char* label) {
  if (is_dict_like(obj)) {
    auto mapping = borrow_dict(obj);
    const auto py_key = py::str(key);
    if (!mapping.contains(py_key)) {
      throw std::runtime_error(
          std::string(label) + " must contain '" + key + "'.");
    }
    return mapping[py_key].cast<py::object>();
  }
  if (!py::hasattr(obj, key)) {
    throw std::runtime_error(
        std::string(label) + " must contain '" + key + "'.");
  }
  return py::reinterpret_borrow<py::object>(obj).attr(key);
}

py::object get_optional_entry_field(
    const py::handle& obj,
    const char* key) {
  if (!obj || obj.is_none()) {
    return py::none();
  }
  if (is_dict_like(obj)) {
    auto mapping = borrow_dict(obj);
    const auto py_key = py::str(key);
    if (!mapping.contains(py_key)) {
      return py::none();
    }
    return mapping[py_key].cast<py::object>();
  }
  if (!py::hasattr(obj, key)) {
    return py::none();
  }
  return py::reinterpret_borrow<py::object>(obj).attr(key);
}

struct TensorViewSpec {
  torch::Tensor tensor;
  std::uintptr_t storage_ptr = 0;
  TensorLayout layout{};
  TensorPrecision precision = TensorPrecision::BF16;
  std::string name;
  std::string layer_name;
  std::optional<std::size_t> tensor_index;
  std::size_t storage_byte_size = 0;
};

std::uintptr_t resolve_storage_ptr(
    const py::handle& tensor_obj,
    const py::handle& entry_obj,
    const torch::Tensor& tensor,
    const TensorLayout& layout) {
  const auto storage_ptr_obj = get_optional_entry_field(entry_obj, "storage_ptr");
  if (!storage_ptr_obj.is_none()) {
    return py::cast<std::uintptr_t>(storage_ptr_obj);
  }
  if (layout.storage_offset == 0) {
    return reinterpret_cast<std::uintptr_t>(tensor.data_ptr());
  }
  auto storage =
      py::reinterpret_borrow<py::object>(tensor_obj).attr("untyped_storage")();
  return py::cast<std::uintptr_t>(storage.attr("data_ptr")());
}

TensorViewSpec build_tensor_view_spec(
    const py::handle& tensor_obj,
    const py::handle& entry_obj,
    std::string name,
    std::string layer_name,
    std::optional<std::size_t> tensor_index,
    bool require_cuda,
    const char* label) {
  TensorViewSpec spec;
  spec.name = std::move(name);
  spec.tensor = py::cast<torch::Tensor>(tensor_obj);
  spec.layer_name = std::move(layer_name);
  spec.tensor_index = tensor_index;
  spec.precision = precision_for_tensor(spec.tensor);
  spec.layout = layout_for_tensor(spec.tensor);
  spec.storage_byte_size =
      byte_size_for_tensor_layout(spec.precision, spec.layout);

  if (require_cuda && !spec.tensor.is_cuda()) {
    throw std::runtime_error(
        std::string(label) + " only supports CUDA tensors.");
  }

  spec.storage_ptr =
      resolve_storage_ptr(tensor_obj, entry_obj, spec.tensor, spec.layout);
  return spec;
}

bool tensor_output_layout_matches_package(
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

TensorViewSpec parse_tensor_entry_object(
    const py::handle& entry_obj,
    std::optional<std::size_t> default_tensor_index,
    bool require_cuda,
    const char* label) {
  const auto name_obj = get_required_entry_field(entry_obj, "name", label);
  const auto tensor_obj = get_required_entry_field(entry_obj, "tensor", label);
  const auto layer_name_obj = get_optional_entry_field(entry_obj, "layer_name");
  const auto tensor_index_obj = get_optional_entry_field(entry_obj, "tensor_index");

  std::optional<std::size_t> tensor_index = default_tensor_index;
  if (!tensor_index_obj.is_none()) {
    tensor_index = py::cast<std::size_t>(tensor_index_obj);
  }

  return build_tensor_view_spec(
      tensor_obj,
      entry_obj,
      py::cast<std::string>(name_obj),
      layer_name_obj.is_none() ? std::string()
                               : py::cast<std::string>(layer_name_obj),
      tensor_index,
      require_cuda,
      label);
}

std::string layer_name_from_mapping(
    const py::handle& layer_names_obj,
    const std::string& name) {
  if (!is_dict_like(layer_names_obj)) {
    return std::string();
  }
  auto layer_names = borrow_dict(layer_names_obj);
  const auto key = py::str(name);
  if (!layer_names.contains(key)) {
    return std::string();
  }
  return py::cast<std::string>(layer_names[key]);
}

std::vector<TensorViewSpec> parse_input_specs(
    const py::object& entries_obj,
    const py::object& layer_names_obj,
    bool require_cuda,
    const char* label) {
  std::vector<TensorViewSpec> specs;
  if (is_dict_like(entries_obj)) {
    auto mapping = borrow_dict(entries_obj);
    specs.reserve(mapping.size());
    std::size_t index = 0;
    for (auto item : mapping) {
      const auto name = py::cast<std::string>(item.first);
      specs.push_back(build_tensor_view_spec(
          item.second,
          py::none(),
          name,
          layer_name_from_mapping(layer_names_obj, name),
          index,
          require_cuda,
          label));
      ++index;
    }
    return specs;
  }

  auto sequence = borrow_sequence(entries_obj);
  specs.reserve(sequence.size());
  std::size_t index = 0;
  for (const auto& item : sequence) {
    specs.push_back(parse_tensor_entry_object(
        item,
        index,
        require_cuda,
        label));
    ++index;
  }
  return specs;
}

std::vector<TensorViewSpec> parse_output_specs(
    const py::object& outputs_obj,
    const char* label) {
  std::vector<TensorViewSpec> specs;
  if (outputs_obj.is_none()) {
    return specs;
  }
  if (is_dict_like(outputs_obj)) {
    auto mapping = borrow_dict(outputs_obj);
    specs.reserve(mapping.size());
    for (auto item : mapping) {
      specs.push_back(build_tensor_view_spec(
          item.second,
          py::none(),
          py::cast<std::string>(item.first),
          std::string(),
          std::nullopt,
          false,
          label));
    }
    return specs;
  }

  auto sequence = borrow_sequence(outputs_obj);
  specs.reserve(sequence.size());
  for (const auto& item : sequence) {
    specs.push_back(parse_tensor_entry_object(
        item,
        std::nullopt,
        false,
        label));
  }
  return specs;
}

std::optional<int> shared_cuda_device_for_specs(
    const std::vector<TensorViewSpec>& specs,
    const char* label) {
  std::optional<int> gpu;
  for (const auto& spec : specs) {
    if (!spec.tensor.is_cuda()) {
      continue;
    }
    if (!gpu.has_value()) {
      gpu = spec.tensor.get_device();
    } else if (*gpu != spec.tensor.get_device()) {
      throw std::runtime_error(
          std::string(label) + " must be on the same CUDA device.");
    }
  }
  return gpu;
}

} // namespace

namespace {
OwnedBuffer borrow_payload_buffer(const torch::Tensor& tensor, std::optional<int>& gpu) {
  if (!tensor.defined() || tensor.scalar_type() != torch::kUInt8 || !tensor.is_contiguous())
    throw std::invalid_argument("payload buffer must be contiguous uint8");
  if (tensor.is_cuda()) {
    if (gpu && *gpu != tensor.get_device()) throw std::invalid_argument("payload buffers must share one GPU");
    gpu = tensor.get_device();
  }
  OwnedBuffer buffer;
  buffer.ptr = tensor.data_ptr();
  buffer.bytes = tensor.numel();
  buffer.location = memory_location_for_tensor(tensor);
  buffer.device = tensor.is_cuda() ? tensor.get_device() : -1;
  buffer.ownership = BufferOwnership::EXTERNAL;
  buffer.owner = std::make_shared<torch::Tensor>(tensor);
  return buffer;
}

void convert_segments(const std::vector<PyPayloadSegment>& source,
    std::vector<tlrc::PayloadSegment>& target, std::optional<int>& gpu) {
  target.reserve(source.size());
  for (const auto& segment : source) {
    tlrc::PayloadSegment out;
    out.offset = segment.offset;
    out.buffer = borrow_payload_buffer(segment.buffer, gpu);
    out.host_registration_offset = segment.host_registration_offset;
    out.host_registration_bytes = segment.host_registration_bytes;
    target.push_back(std::move(out));
  }
}
}  // namespace

tlrc::TlrPackage package_to_core_view(
    const PyTlrPackage& package, std::optional<int>& gpu) {
  tlrc::TlrPackage out;
  auto section = [&](const torch::Tensor& flat,
      const std::optional<std::vector<PyPayloadSegment>>& segments, OwnedBuffer& buffer,
      std::optional<std::vector<PayloadSegment>>& target) {
    if (flat.defined()) buffer = borrow_payload_buffer(flat, gpu);
    if (segments) {
      target.emplace();
      convert_segments(*segments, *target, gpu);
    }
  };
  section(package.exp_payload, package.exp_segments, out.exp_payload, out.exp_segments);
  section(package.sm_payload, package.sm_segments, out.sm_payload, out.sm_segments);
  out.meta = package.meta;
  out.discarded_tensor_indices = package.discarded_tensor_indices;
  return out;
}

CompressBindingResult compress_entries_to_package(
    const py::object& entries_obj,
    const py::object& layer_names_obj,
    const CodecOptions& codec_opts,
    const SchedulerOptions& scheduler_opts,
    MemoryLocation output_location,
    bool generate_report,
    CompressionMode compression_mode, const py::object& destination_allocator) {
  const auto marshal_t0 = generate_report
                              ? std::chrono::steady_clock::now()
                              : std::chrono::steady_clock::time_point{};
  if (py::len(entries_obj) == 0) {
    throw std::runtime_error("entries must not be empty.");
  }

  auto specs = parse_input_specs(
      entries_obj,
      layer_names_obj,
      false,
      "tensor entry");

  tlrc::EncodeRequest request;
  request.output_location = output_location;
  request.compression_mode = compression_mode;
  request.split_merge_opts.gpu =
      shared_cuda_device_for_specs(specs, "All CUDA input tensors")
          .value_or(current_cuda_device());
  request.codec_opts = codec_opts;
  request.scheduler_opts = scheduler_opts;
  request.report_opts.generate_report = generate_report ? 1 : 0;
  request.tensors.reserve(specs.size());
  std::shared_ptr<PyTorchPackageBufferState> torch_package_buffers;
  if (output_location == MemoryLocation::DEVICE && destination_allocator.is_none()) {
    torch_package_buffers = make_torch_package_buffer_state();
    request.package_buffer_allocator =
        make_torch_package_buffer_allocator(
            torch_package_buffers,
            request.split_merge_opts.gpu);
  }

  for (const auto& spec : specs) {
    if (!spec.tensor_index.has_value()) {
      throw std::runtime_error(
          "tensor entry must provide tensor_index for compression");
    }
    tlrc::TensorInputView view;
    view.ptr = reinterpret_cast<void*>(spec.storage_ptr);
    view.storage_byte_size = spec.storage_byte_size;
    view.precision = spec.precision;
    view.layout = spec.layout;
    view.name = spec.name;
    view.layer_name = spec.layer_name;
    view.tensor_index = *spec.tensor_index;
    request.tensors.push_back(std::move(view));
  }
  const double python_marshal_ms =
      generate_report
          ? std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - marshal_t0).count()
          : 0.0;

  // Release the GIL across the pure core CUDA path. DEVICE package output
  // installs a LibTorch allocator callback so the core can allocate
  // PyTorch-owned payload tensors; keep the GIL for that path to avoid
  // crossing Python/PyTorch ownership boundaries under a released GIL.
  if (!destination_allocator.is_none()) {
    request.destination_allocator = [&](const TlrPackageMeta& meta) {
      py::gil_scoped_acquire gil;
      const auto selected = destination_allocator(TlrPackageMeta(meta)).cast<PyPayloadDestinations>();
      PayloadDestinations output;
      std::optional<int> gpu;
      convert_segments(selected.exp_segments, output.exp_segments, gpu);
      convert_segments(selected.sm_segments, output.sm_segments, gpu);
      output.discarded_tensor_indices = selected.discarded_tensor_indices;
      return output;
    };
  }
  tlrc::EncodeResult result;
  if (torch_package_buffers) {
    result = tlrc::encode(request);
  } else {
    py::gil_scoped_release release_gil;
    result = tlrc::encode(request);
  }
  const auto gpu = request.split_merge_opts.gpu;

  CompressBindingResult out;
  try {
    out.package = package_from_result_buffers(
        result.package,
        gpu,
        torch_package_buffers);
  } catch (...) {
    tlrc::free_tlr_package(result.package);
    result.report.reset();
    throw;
  }
  out.report = result.report;
  if (out.report.has_value()) {
    out.report->summary.python_marshal_ms += python_marshal_ms;
    out.report->summary.total_ms += python_marshal_ms;
  }
  tlrc::free_tlr_package(result.package);
  result.report.reset();
  return out;
}

namespace {
py::list decompress_request_to_entries(tlrc::DecodeRequest request,
    const DecompressSelection& selection, const py::object& outputs_obj, bool generate_report,
    std::optional<LibraryRunReport>* report_out, std::chrono::steady_clock::time_point marshal_t0) {
  const auto alloc_t0 = generate_report
                            ? std::chrono::steady_clock::now()
                            : std::chrono::steady_clock::time_point{};
  const auto selection_summary =
      tlrc::top::collect_selected_descriptors(
          request.package.meta,
          selection);

  py::list out_entries;
  request.outputs.reserve(selection_summary.selected_descs.size());
  double output_alloc_ms = 0.0;
  if (outputs_obj.is_none()) {
    for (const auto* desc : selection_summary.selected_descs) {
      const auto dtype = scalar_type_for_precision(desc->precision);
      const auto required_storage_elems = desc->layout.required_storage_elems();
      auto storage_tensor = torch::empty(
          {static_cast<int64_t>(required_storage_elems)},
          torch::TensorOptions()
              .dtype(dtype)
              .device(torch_device_for_location(
                  MemoryLocation::DEVICE,
                  request.split_merge_opts.gpu)));
      auto tensor = storage_tensor.as_strided(
          sizes_from_layout(desc->layout),
          strides_from_layout(desc->layout),
          desc->layout.storage_offset);

      tlrc::TensorOutputView view;
      view.ptr = storage_tensor.data_ptr();
      view.storage_byte_size = desc->source_storage_byte_size;
      view.precision = desc->precision;
      view.layout = desc->layout;
      view.name = desc->name;
      view.layer_name = desc->layer_name;
      view.tensor_index = desc->tensor_index;
      request.outputs.push_back(std::move(view));

      out_entries.append(py::make_tuple(
          desc->name,
          std::move(tensor),
          desc->layer_name,
          desc->tensor_index));
    }
    if (generate_report) {
      output_alloc_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - alloc_t0).count();
    }
  } else {
    auto output_specs = parse_output_specs(outputs_obj, "output tensor entry");
    if (output_specs.size() != selection_summary.selected_descs.size()) {
      throw std::runtime_error(
          "outputs must match the selected tensor count exactly when reusing outputs");
    }

    std::unordered_map<std::size_t, const TensorViewSpec*> specs_by_index;
    std::unordered_map<std::string, const TensorViewSpec*> specs_by_name;
    for (const auto& spec : output_specs) {
      if (spec.tensor_index.has_value()) {
        const auto inserted =
            specs_by_index.emplace(*spec.tensor_index, &spec);
        if (!inserted.second) {
          throw std::runtime_error(
              "output tensor entries must have unique tensor_index values");
        }
      }
      const auto inserted = specs_by_name.emplace(spec.name, &spec);
      if (!inserted.second) {
        throw std::runtime_error(
            "output tensor entries must have unique names");
      }
    }

    std::unordered_set<const TensorViewSpec*> used_specs;
    for (const auto* desc : selection_summary.selected_descs) {
      const TensorViewSpec* spec = nullptr;
      const auto by_index = specs_by_index.find(desc->tensor_index);
      if (by_index != specs_by_index.end()) {
        spec = by_index->second;
      } else {
        const auto by_name = specs_by_name.find(desc->name);
        if (by_name != specs_by_name.end()) {
          spec = by_name->second;
        }
      }

      if (spec == nullptr) {
        throw std::runtime_error(
            "failed to match a reusable output tensor for tensor '" +
            desc->name + "'");
      }
      if (!used_specs.insert(spec).second) {
        throw std::runtime_error(
            "the same reusable output tensor was matched more than once");
      }
      if (spec->precision != desc->precision) {
        throw std::runtime_error(
            "reusable output tensor precision does not match package metadata for tensor '" +
            desc->name + "'");
      }
      if (!tensor_output_layout_matches_package(spec->layout, desc->layout)) {
        throw std::runtime_error(
            "reusable output tensor layout does not match package metadata for tensor '" +
            desc->name + "'");
      }

      tlrc::TensorOutputView view;
      view.ptr = reinterpret_cast<void*>(spec->storage_ptr);
      view.storage_byte_size = spec->storage_byte_size;
      view.precision = spec->precision;
      view.layout = spec->layout;
      view.name = desc->name;
      view.layer_name = desc->layer_name;
      view.tensor_index = desc->tensor_index;
      request.outputs.push_back(std::move(view));

      out_entries.append(py::make_tuple(
          desc->name,
          spec->tensor,
          desc->layer_name,
          desc->tensor_index));
    }
  }
  const double python_marshal_ms =
      generate_report
          ? std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - marshal_t0).count() -
                output_alloc_ms
          : 0.0;

  // Release the GIL across CUDA work. Output tensors remain in out_entries;
  // source tensors remain in the package argument or native segment owners.
  // Allocator read locks remain the external caller's responsibility. Do not
  // touch any py::object until the GIL is reacquired.
  tlrc::DecodeResult result;
  {
    py::gil_scoped_release release_gil;
    result = tlrc::decode(request);
  }
  if (report_out != nullptr) {
    *report_out = result.report;
    if (report_out->has_value()) {
      (*report_out)->summary.python_marshal_ms += python_marshal_ms;
      (*report_out)->summary.output_alloc_ms += output_alloc_ms;
      (*report_out)->summary.total_ms += python_marshal_ms + output_alloc_ms;
    }
  }
  return out_entries;
}
}  // namespace

py::list decompress_package_to_entries(
    const PyTlrPackage& package,
    const DecompressSelection& selection,
    const py::object& outputs_obj,
    const SchedulerOptions& scheduler_opts,
    bool generate_report,
    std::optional<LibraryRunReport>* report_out) {
  const auto marshal_t0 = generate_report ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  std::optional<int> gpu;
  tlrc::DecodeRequest request;
  request.package = package_to_core_view(package, gpu);
  request.selection = selection;
  request.scheduler_opts = scheduler_opts;
  request.report_opts.generate_report = generate_report ? 1 : 0;
  request.split_merge_opts.gpu = gpu.value_or(current_cuda_device());

  return decompress_request_to_entries(std::move(request), selection, outputs_obj, generate_report, report_out, marshal_t0);
}

} // namespace tlrc::python
