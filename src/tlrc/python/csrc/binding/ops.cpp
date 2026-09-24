#include "bindings.h"

#include <pybind11/stl.h>

#include <optional>
#include <utility>

namespace tlrc::python {

void bind_ops(py::module_& m) {
  m.def("shutdown_workspace_pool", &tlrc::shutdown_workspace_pool,
        py::call_guard<py::gil_scoped_release>(),
        "Release cached native workspaces at a quiescent operation boundary.");
  m.def(
      "_encode",
      [](const py::object& entries,
         const py::object& layer_names,
         const CodecOptions& codec_opts,
         const SchedulerOptions& scheduler_opts,
         const std::string& output_location,
         bool generate_report,
         CompressionMode compression_mode, const py::object& destination_allocator) -> py::tuple {
        auto result = compress_entries_to_package(
            entries,
            layer_names,
            codec_opts,
            scheduler_opts,
            parse_output_location(output_location),
            generate_report,
            compression_mode, destination_allocator);

        py::object package_obj = py::cast(std::move(result.package));
        if (result.report.has_value()) {
          py::object report_obj = py::cast(*result.report);
          return py::make_tuple(std::move(package_obj), std::move(report_obj));
        }
        return py::make_tuple(std::move(package_obj), py::none());
      });

  m.def(
      "_decode",
      [](const PyTlrPackage& package,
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

} // namespace tlrc::python
