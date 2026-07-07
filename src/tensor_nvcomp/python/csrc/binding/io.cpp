#include "bindings.h"

#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace tensor_nvcomp_pybind {

void bind_io(py::module_& m) {
  m.def(
      "serialize_compression_package_meta_binary",
      [](const CompressionPackageMeta& meta) {
        const auto bytes =
            tensor_nvcomp::serialize_compression_package_meta_binary(meta);
        return py::bytes(
            reinterpret_cast<const char*>(bytes.data()),
            static_cast<py::ssize_t>(bytes.size()));
      });

  m.def(
      "deserialize_compression_package_meta_binary",
      [](py::bytes payload) {
        const std::string bytes = payload;
        return tensor_nvcomp::deserialize_compression_package_meta_binary(
            bytes.data(),
            bytes.size());
      });

  m.def(
      "_load_compression_package_from_file",
      [](const std::string& package_path,
         const PackageLoadOptions& opts) {
        PackageLoadOptions load_opts = opts;
        std::shared_ptr<PyTorchPackageBufferState> torch_buffers;
        if (load_opts.target == PackageLoadTarget::DEVICE_STAGED) {
          torch_buffers = make_torch_package_buffer_state();
          load_opts.package_buffer_allocator =
              make_torch_package_buffer_allocator(torch_buffers, load_opts.gpu);
        }
        auto result = tensor_nvcomp::load_compression_package_from_file(
            package_path,
            load_opts);
        return package_load_result_to_python(
            std::move(result),
            load_opts.gpu,
            torch_buffers);
      });

  m.def(
      "_save_compression_package_to_file",
      [](const PyCompressionPackage& package,
         const std::string& package_path,
         const PackageSaveOptions& opts) {
        if (package.exp_payload.scalar_type() != torch::kUInt8 ||
            package.sm_payload.scalar_type() != torch::kUInt8) {
          throw std::runtime_error("exp_payload and sm_payload must be torch.uint8 tensors.");
        }
        if (!package.exp_payload.is_contiguous() || !package.sm_payload.is_contiguous()) {
          throw std::runtime_error("exp_payload and sm_payload must be contiguous torch.uint8 tensors.");
        }

        const auto gpu = shared_package_gpu(package.exp_payload, package.sm_payload);
        tensor_nvcomp::CompressionPackage core_package;
        core_package.exp_payload.ptr = package.exp_payload.data_ptr();
        core_package.exp_payload.bytes =
            static_cast<std::size_t>(package.exp_payload.numel()) *
            package.exp_payload.element_size();
        core_package.exp_payload.location = memory_location_for_tensor(package.exp_payload);
        core_package.exp_payload.ownership = BufferOwnership::EXTERNAL;
        core_package.exp_payload.device = package.exp_payload.is_cuda()
            ? package.exp_payload.get_device()
            : -1;
        core_package.sm_payload.ptr = package.sm_payload.data_ptr();
        core_package.sm_payload.bytes =
            static_cast<std::size_t>(package.sm_payload.numel()) *
            package.sm_payload.element_size();
        core_package.sm_payload.location = memory_location_for_tensor(package.sm_payload);
        core_package.sm_payload.ownership = BufferOwnership::EXTERNAL;
        core_package.sm_payload.device = package.sm_payload.is_cuda()
            ? package.sm_payload.get_device()
            : -1;
        core_package.meta = package.meta;

        PackageSaveOptions save_opts = opts;
        if (gpu.has_value()) {
          save_opts.gpu = *gpu;
        }

        PackageSaveResult result;
        {
          py::gil_scoped_release release_gil;
          result = tensor_nvcomp::save_compression_package_to_file(
              core_package,
              package_path,
              save_opts);
        }
        return package_save_result_to_python(result);
      });
}

} // namespace tensor_nvcomp_pybind
