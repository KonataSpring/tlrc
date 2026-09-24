#include "bindings.h"

#include <pybind11/stl.h>

namespace tlrc::python {

void bind_package(py::module_& m) {
  py::class_<PyPayloadDestinations>(m, "PayloadDestinations")
      .def(py::init<>())
      .def_readwrite("exp_segments", &PyPayloadDestinations::exp_segments)
      .def_readwrite("sm_segments", &PyPayloadDestinations::sm_segments)
      .def_readwrite("discarded_tensor_indices", &PyPayloadDestinations::discarded_tensor_indices);
  py::class_<PyPayloadSegment>(m, "PayloadSegment")
      .def(py::init([](torch::Tensor buffer, std::size_t offset, std::size_t registration_offset,
                       std::size_t registration_bytes) {
        return PyPayloadSegment{std::move(buffer), offset, registration_offset, registration_bytes};
      }), py::arg("buffer"), py::arg("offset"), py::arg("host_registration_offset") = 0,
          py::arg("host_registration_bytes") = 0)
      .def_readwrite("buffer", &PyPayloadSegment::buffer)
      .def_readwrite("offset", &PyPayloadSegment::offset)
      .def_readwrite("host_registration_offset", &PyPayloadSegment::host_registration_offset)
      .def_readwrite("host_registration_bytes", &PyPayloadSegment::host_registration_bytes);
  py::class_<TensorLayout>(m, "TensorLayout")
      .def(py::init<>())
      .def_readwrite("rank", &TensorLayout::rank)
      .def_readwrite("sizes", &TensorLayout::sizes)
      .def_readwrite("strides", &TensorLayout::strides)
      .def_readwrite("storage_offset", &TensorLayout::storage_offset)
      .def_readwrite("is_contiguous", &TensorLayout::is_contiguous)
      .def("numel", &TensorLayout::numel)
      .def("required_storage_elems", &TensorLayout::required_storage_elems);

  py::class_<TensorPartDescriptor>(m, "TensorPartDescriptor")
      .def(py::init<>())
      .def(py::init<const TensorPartDescriptor&>())
      .def_readwrite("tensor_index", &TensorPartDescriptor::tensor_index)
      .def_readwrite("name", &TensorPartDescriptor::name)
      .def_readwrite("layer_name", &TensorPartDescriptor::layer_name)
      .def_readwrite("precision", &TensorPartDescriptor::precision)
      .def_readwrite("layout", &TensorPartDescriptor::layout)
      .def_readwrite(
          "source_storage_byte_offset",
          &TensorPartDescriptor::source_storage_byte_offset)
      .def_readwrite(
          "source_storage_byte_size",
          &TensorPartDescriptor::source_storage_byte_size)
      .def_readwrite("exp_storage_kind", &TensorPartDescriptor::exp_storage_kind)
      .def_readwrite("exp_codec_backend", &TensorPartDescriptor::exp_codec_backend)
      .def_readwrite("exp_codec_data_type", &TensorPartDescriptor::exp_codec_data_type)
      .def_readwrite("direct_byte_fallback", &TensorPartDescriptor::direct_byte_fallback)
      .def_readwrite("exp_logical_bytes", &TensorPartDescriptor::exp_logical_bytes)
      .def_readwrite("exp_stored_bytes", &TensorPartDescriptor::exp_stored_bytes)
      .def_readwrite("exp_payload_offset", &TensorPartDescriptor::exp_payload_offset)
      .def_readwrite(
          "exp_low_level_subchunk_compressed_sizes",
          &TensorPartDescriptor::exp_low_level_subchunk_compressed_sizes)
      .def_readwrite("sm_storage_kind", &TensorPartDescriptor::sm_storage_kind)
      .def_readwrite("sm_codec_backend", &TensorPartDescriptor::sm_codec_backend)
      .def_readwrite("sm_low_level_subchunk_compressed_sizes", &TensorPartDescriptor::sm_low_level_subchunk_compressed_sizes)
      .def_readwrite("sm_logical_bytes", &TensorPartDescriptor::sm_logical_bytes)
      .def_readwrite("sm_stored_bytes", &TensorPartDescriptor::sm_stored_bytes)
      .def_readwrite("sm_payload_offset", &TensorPartDescriptor::sm_payload_offset);

  py::class_<TlrPackageMeta>(m, "TlrPackageMeta")
      .def(py::init<>())
      .def_readwrite("version", &TlrPackageMeta::version)
      .def_readwrite("compression_mode", &TlrPackageMeta::compression_mode)
      .def_readwrite("codec_opts", &TlrPackageMeta::codec_opts)
      .def_readwrite(
          "original_packed_storage_bytes",
          &TlrPackageMeta::original_packed_storage_bytes)
      .def_readwrite("tensor_count", &TlrPackageMeta::tensor_count)
      .def_readwrite("exp_payload_bytes", &TlrPackageMeta::exp_payload_bytes)
      .def_readwrite("sm_payload_bytes", &TlrPackageMeta::sm_payload_bytes)
      .def_readwrite("payload_holes", &TlrPackageMeta::payload_holes)
      .def_readwrite("payload_alignment", &TlrPackageMeta::payload_alignment)
      .def_readwrite("tensors", &TlrPackageMeta::tensors);

  py::class_<TlrPackageContainerInfo>(m, "TlrPackageContainerInfo")
      .def_property_readonly(
          "meta",
          [](TlrPackageContainerInfo& info) -> TlrPackageMeta& {
            return info.meta;
          },
          py::return_value_policy::reference_internal)
      .def_readonly("meta_offset", &TlrPackageContainerInfo::meta_offset)
      .def_readonly("meta_bytes", &TlrPackageContainerInfo::meta_bytes)
      .def_readonly("exp_offset", &TlrPackageContainerInfo::exp_offset)
      .def_readonly("exp_bytes", &TlrPackageContainerInfo::exp_bytes)
      .def_readonly("sm_offset", &TlrPackageContainerInfo::sm_offset)
      .def_readonly("sm_bytes", &TlrPackageContainerInfo::sm_bytes)
      .def_readonly("total_bytes", &TlrPackageContainerInfo::total_bytes);

  py::class_<PyTlrPackage>(m, "TlrPackage")
      .def(py::init([](TlrPackageMeta meta, const py::object& exp, const py::object& sm,
          std::optional<std::vector<PyPayloadSegment>> exp_segments,
          std::optional<std::vector<PyPayloadSegment>> sm_segments,
          std::vector<std::size_t> discarded) {
        PyTlrPackage out;
        out.meta = std::move(meta);
        if (!exp.is_none()) out.exp_payload = exp.cast<torch::Tensor>();
        if (!sm.is_none()) out.sm_payload = sm.cast<torch::Tensor>();
        out.exp_segments = std::move(exp_segments);
        out.sm_segments = std::move(sm_segments);
        out.discarded_tensor_indices = std::move(discarded);
        return out;
      }), py::arg("meta") = TlrPackageMeta{}, py::kw_only(),
          py::arg("exp_payload") = py::none(), py::arg("sm_payload") = py::none(),
          py::arg("exp_segments") = py::none(), py::arg("sm_segments") = py::none(),
          py::arg("discarded_tensor_indices") = std::vector<std::size_t>{})
      .def_readwrite("exp_segments", &PyTlrPackage::exp_segments)
      .def_readwrite("sm_segments", &PyTlrPackage::sm_segments)
      .def_readwrite("discarded_tensor_indices", &PyTlrPackage::discarded_tensor_indices)
      .def_readwrite("exp_payload", &PyTlrPackage::exp_payload)
      .def_readwrite("sm_payload", &PyTlrPackage::sm_payload)
      .def_readwrite("meta", &PyTlrPackage::meta);

  py::class_<PyPackageLoadResult>(m, "PackageLoadResult")
      .def(py::init<>())
      .def_readwrite("package", &PyPackageLoadResult::package)
      .def_readwrite("total_wall_ms", &PyPackageLoadResult::total_wall_ms)
      .def_readwrite("meta_read_ms", &PyPackageLoadResult::meta_read_ms)
      .def_readwrite("payload_read_ms", &PyPackageLoadResult::payload_read_ms)
      .def_readwrite("host_to_device_ms", &PyPackageLoadResult::host_to_device_ms)
      .def_readwrite("device_alloc_ms", &PyPackageLoadResult::device_alloc_ms)
      .def_readwrite("staging_alloc_ms", &PyPackageLoadResult::staging_alloc_ms)
      .def_readwrite("staging_free_ms", &PyPackageLoadResult::staging_free_ms)
      .def_readwrite("event_create_ms", &PyPackageLoadResult::event_create_ms)
      .def_readwrite("event_destroy_ms", &PyPackageLoadResult::event_destroy_ms)
      .def_readwrite("payload_open_ms", &PyPackageLoadResult::payload_open_ms)
      .def_readwrite("exp_payload_read_ms", &PyPackageLoadResult::exp_payload_read_ms)
      .def_readwrite("sm_payload_read_ms", &PyPackageLoadResult::sm_payload_read_ms)
      .def_readwrite("exp_host_to_device_ms", &PyPackageLoadResult::exp_host_to_device_ms)
      .def_readwrite("sm_host_to_device_ms", &PyPackageLoadResult::sm_host_to_device_ms)
      .def_readwrite("exp_bytes", &PyPackageLoadResult::exp_bytes)
      .def_readwrite("sm_bytes", &PyPackageLoadResult::sm_bytes)
      .def_readwrite("meta_bytes", &PyPackageLoadResult::meta_bytes)
      .def_readwrite(
          "effective_staging_chunk_bytes",
          &PyPackageLoadResult::effective_staging_chunk_bytes)
      .def_readwrite("staging_slot_count", &PyPackageLoadResult::staging_slot_count)
      .def_readwrite("payload_chunk_count", &PyPackageLoadResult::payload_chunk_count)
      .def_readwrite(
          "exp_payload_chunk_count",
          &PyPackageLoadResult::exp_payload_chunk_count)
      .def_readwrite(
          "sm_payload_chunk_count",
          &PyPackageLoadResult::sm_payload_chunk_count);

  py::class_<PyPackageSaveResult>(m, "PackageSaveResult")
      .def(py::init<>())
      .def_readwrite("total_wall_ms", &PyPackageSaveResult::total_wall_ms)
      .def_readwrite("meta_write_ms", &PyPackageSaveResult::meta_write_ms)
      .def_readwrite("payload_write_ms", &PyPackageSaveResult::payload_write_ms)
      .def_readwrite("device_to_host_ms", &PyPackageSaveResult::device_to_host_ms)
      .def_readwrite("file_bytes", &PyPackageSaveResult::file_bytes)
      .def_readwrite("meta_bytes", &PyPackageSaveResult::meta_bytes)
      .def_readwrite("exp_bytes", &PyPackageSaveResult::exp_bytes)
      .def_readwrite("sm_bytes", &PyPackageSaveResult::sm_bytes)
      .def_readwrite("payload_chunk_count", &PyPackageSaveResult::payload_chunk_count);
}

} // namespace tlrc::python
