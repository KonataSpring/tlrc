#include "bindings.h"

#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace tlrc::python {

namespace {

std::size_t validate_cpu_container_tensor(const torch::Tensor& container) {
  if (!container.defined()) {
    throw std::runtime_error("package container tensor must be defined");
  }
  if (container.scalar_type() != torch::kUInt8) {
    throw std::runtime_error("package container must be a torch.uint8 tensor");
  }
  if (!container.device().is_cpu()) {
    throw std::runtime_error(
        "package container inspection requires a CPU tensor");
  }
  if (!container.is_contiguous()) {
    throw std::runtime_error("package container must be contiguous");
  }
  return static_cast<std::size_t>(container.numel());
}

} // namespace

void bind_io(py::module_& m) {
  m.def(
      "serialize_tlr_package_meta_binary",
      [](const TlrPackageMeta& meta) {
        const auto bytes =
            tlrc::serialize_tlr_package_meta_binary(meta);
        return py::bytes(
            reinterpret_cast<const char*>(bytes.data()),
            static_cast<py::ssize_t>(bytes.size()));
      });

  m.def(
      "deserialize_tlr_package_meta_binary",
      [](py::bytes payload) {
        const std::string bytes = payload;
        return tlrc::deserialize_tlr_package_meta_binary(
            bytes.data(),
            bytes.size());
      });

  m.def(
      "serialize_tlr_package_container_prefix",
      [](const TlrPackageMeta& meta) {
        const auto bytes =
            tlrc::serialize_tlr_package_container_prefix(meta);
        return py::bytes(
            reinterpret_cast<const char*>(bytes.data()),
            static_cast<py::ssize_t>(bytes.size()));
      });

  m.def(
      "_tlr_package_container_declared_size",
      [](const torch::Tensor& container) {
        const std::size_t available_bytes =
            validate_cpu_container_tensor(container);
        return tlrc::tlr_package_container_declared_size(
            container.data_ptr(),
            available_bytes);
      });

  m.def(
      "_inspect_tlr_package_container",
      [](const torch::Tensor& container) {
        const std::size_t available_bytes =
            validate_cpu_container_tensor(container);
        return tlrc::inspect_tlr_package_container(
            container.data_ptr(),
            available_bytes);
      });

  m.def(
      "_load_tlr_package_from_file",
      [](const std::string& package_path,
         const PackageLoadOptions& opts) {
        PackageLoadOptions load_opts = opts;
        std::shared_ptr<PyTorchPackageBufferState> torch_buffers;
        if (load_opts.target == PackageLoadTarget::DEVICE_STAGED) {
          torch_buffers = make_torch_package_buffer_state();
          load_opts.package_buffer_allocator =
              make_torch_package_buffer_allocator(torch_buffers, load_opts.gpu);
        }
        auto result = tlrc::load_tlr_package_from_file(
            package_path,
            load_opts);
        return package_load_result_to_python(
            std::move(result),
            load_opts.gpu,
            torch_buffers);
      });

  m.def(
      "_save_tlr_package_to_file",
      [](const PyTlrPackage& package,
         const std::string& package_path,
         const PackageSaveOptions& opts) {
        std::optional<int> gpu;
        auto core_package = package_to_core_view(package, gpu);

        PackageSaveOptions save_opts = opts;
        if (gpu.has_value()) {
          save_opts.gpu = *gpu;
        }

        PackageSaveResult result;
        {
          py::gil_scoped_release release_gil;
          result = tlrc::save_tlr_package_to_file(
              core_package,
              package_path,
              save_opts);
        }
        return package_save_result_to_python(result);
      });
}

} // namespace tlrc::python
