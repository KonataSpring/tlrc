#include "bindings.h"

#include <pybind11/stl.h>

#include <optional>
#include <utility>

namespace bftc::python {

void bind_ops(py::module_& m) {
  m.def("_tensors_split_compress_to_segments", [](const py::object& entries,
      const py::object& layers, const CodecOptions& codec, const SchedulerOptions& scheduler,
      bool metrics, CompressionMode mode, const py::object& allocator) {
    auto result = compress_entries_to_package(entries, layers, codec, scheduler,
        MemoryLocation::HOST, metrics, mode, allocator);
    return py::make_tuple(result.package.meta, result.report ? py::cast(*result.report) : py::none());
  });
  m.def("_tensors_decompress_merge_segments", [](const CompressionPackageMeta& meta,
      const std::vector<PyPayloadSegment>& exp, const std::vector<PyPayloadSegment>& sm,
      const DecompressSelection& selection, const py::object& outputs,
      const SchedulerOptions& scheduler, bool metrics) {
    std::optional<LibraryRunReport> report;
    auto entries = decompress_segments_to_entries(meta, exp, sm, selection, outputs, scheduler, metrics, &report);
    return py::make_tuple(entries, report ? py::cast(*report) : py::none());
  });
  m.def("shutdown_workspace_pool", &bftc::shutdown_workspace_pool,
        py::call_guard<py::gil_scoped_release>(),
        "Release cached native workspaces at a quiescent operation boundary.");
  m.def(
      "_tensors_split_compress",
      [](const py::object& entries,
         const py::object& layer_names,
         const CodecOptions& codec_opts,
         const SchedulerOptions& scheduler_opts,
         const std::string& output_location,
         bool generate_report,
         CompressionMode compression_mode) -> py::tuple {
        auto result = compress_entries_to_package(
            entries,
            layer_names,
            codec_opts,
            scheduler_opts,
            parse_output_location(output_location),
            generate_report,
            compression_mode);

        py::object package_obj = py::cast(std::move(result.package));
        if (result.report.has_value()) {
          py::object report_obj = py::cast(*result.report);
          return py::make_tuple(std::move(package_obj), std::move(report_obj));
        }
        return py::make_tuple(std::move(package_obj), py::none());
      });

  m.def(
      "_tensors_decompress_merge",
      [](const PyCompressionPackage& package,
         const DecompressSelection& selection,
         const py::object& outputs,
         const SchedulerOptions& scheduler_opts,
         bool generate_report) -> py::tuple {
        std::optional<LibraryRunReport> report;
        auto entries = decompress_package_to_entries(
            package,
            selection,
            outputs,
            scheduler_opts,
            generate_report,
            &report);
        if (report.has_value()) {
          return py::make_tuple(std::move(entries), py::cast(*report));
        }
        return py::make_tuple(std::move(entries), py::none());
      });
}

} // namespace bftc::python
