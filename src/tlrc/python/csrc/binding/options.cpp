#include "bindings.h"
#include "top/option_domains.h"

#include <pybind11/stl.h>

namespace tlrc::python {

void bind_options(py::module_& m) {
  py::class_<CodecOptions>(m, "CodecOptions")
      .def(py::init<>())
      .def_readwrite("algorithm", &CodecOptions::algorithm)
      .def_readwrite("data_type", &CodecOptions::data_type)
      .def_readwrite("chunk_size", &CodecOptions::chunk_size)
      .def_readwrite(
          "cascaded_internal_chunk_bytes",
          &CodecOptions::cascaded_internal_chunk_bytes)
      .def_readwrite("cascaded_rles", &CodecOptions::cascaded_rles)
      .def_readwrite("cascaded_deltas", &CodecOptions::cascaded_deltas)
      .def_readwrite("cascaded_use_bp", &CodecOptions::cascaded_use_bp)
      .def_readwrite("bitcomp_algorithm", &CodecOptions::bitcomp_algorithm)
      .def_readwrite("deflate_algorithm", &CodecOptions::deflate_algorithm)
      .def_readwrite("gdeflate_algorithm", &CodecOptions::gdeflate_algorithm)
      .def_readwrite("ans_scheme", &CodecOptions::ans_scheme)
      .def_readwrite("checksum_mode", &CodecOptions::checksum_mode)
      .def_readwrite("bitstream_mode", &CodecOptions::bitstream_mode)
      .def_readwrite("decompress_backend", &CodecOptions::decompress_backend)
      .def_readwrite(
          "sort_before_hw_decompress",
          &CodecOptions::sort_before_hw_decompress);

  py::class_<SchedulerOptions>(m, "SchedulerOptions")
      .def(py::init<>())
      .def_property_readonly_static("supported_input_staging_window_bytes", [](py::object) {
        return py::tuple(py::cast(top::kInputStagingWindowBytes));
      })
      .def_readwrite("execution_mode", &SchedulerOptions::execution_mode)
      .def_readwrite("enable_input_prefetch", &SchedulerOptions::enable_input_prefetch)
      .def_readwrite("pinned_memory_fraction", &SchedulerOptions::pinned_memory_fraction)
      .def_readwrite("input_staging_window_bytes", &SchedulerOptions::input_staging_window_bytes)
      .def_readwrite(
          "batch_memory_fraction",
          &SchedulerOptions::batch_memory_fraction)
      .def_readwrite(
          "batched_codec_backend",
          &SchedulerOptions::batched_codec_backend)
      .def_readwrite("workspace_reuse", &SchedulerOptions::workspace_reuse)
      .def_readwrite(
          "pinned_host_outputs",
          &SchedulerOptions::pinned_host_outputs)
      .def_readwrite("use_default_stream", &SchedulerOptions::use_default_stream)
      .def_property(
          "external_stream",
          [](const SchedulerOptions& opts) {
            return reinterpret_cast<std::uintptr_t>(opts.external_stream);
          },
          [](SchedulerOptions& opts, std::uintptr_t stream) {
            opts.external_stream = reinterpret_cast<cudaStream_t>(stream);
          });

  py::class_<PackageLoadOptions>(m, "PackageLoadOptions")
      .def(py::init<>())
      .def_readwrite("target", &PackageLoadOptions::target)
      .def_readwrite("gpu", &PackageLoadOptions::gpu)
      .def_readwrite(
          "staging_chunk_bytes",
          &PackageLoadOptions::staging_chunk_bytes)
      .def_readwrite("staging_memory", &PackageLoadOptions::staging_memory)
      .def_readwrite("use_default_stream", &PackageLoadOptions::use_default_stream)
      .def_readwrite("collect_io_metrics", &PackageLoadOptions::collect_io_metrics)
      .def_property(
          "external_stream",
          [](const PackageLoadOptions& opts) {
            return reinterpret_cast<std::uintptr_t>(opts.external_stream);
          },
          [](PackageLoadOptions& opts, std::uintptr_t stream) {
            opts.external_stream = reinterpret_cast<cudaStream_t>(stream);
          });

  py::class_<PackageSaveOptions>(m, "PackageSaveOptions")
      .def(py::init<>())
      .def_readwrite("gpu", &PackageSaveOptions::gpu)
      .def_readwrite(
          "staging_chunk_bytes",
          &PackageSaveOptions::staging_chunk_bytes)
      .def_readwrite("use_default_stream", &PackageSaveOptions::use_default_stream)
      .def_readwrite("collect_io_metrics", &PackageSaveOptions::collect_io_metrics)
      .def_property(
          "external_stream",
          [](const PackageSaveOptions& opts) {
            return reinterpret_cast<std::uintptr_t>(opts.external_stream);
          },
          [](PackageSaveOptions& opts, std::uintptr_t stream) {
            opts.external_stream = reinterpret_cast<cudaStream_t>(stream);
          });

  py::class_<DecompressSelection>(m, "DecompressSelection")
      .def(py::init<>())
      .def_readwrite("tensor_names", &DecompressSelection::tensor_names)
      .def_readwrite("layer_names", &DecompressSelection::layer_names)
      .def_readwrite("tensor_indices", &DecompressSelection::tensor_indices)
      .def_readwrite("decompress_all", &DecompressSelection::decompress_all);
}

} // namespace tlrc::python
