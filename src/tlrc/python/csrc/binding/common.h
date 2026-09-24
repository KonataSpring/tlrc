#pragma once

#include <tlrc/tlrc.h>

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace tlrc::python {

using tlrc::ANSCompressionType;
using tlrc::BatchPlannerBatchReport;
using tlrc::BatchPlannerReport;
using tlrc::BatchedCodecBackend;
using tlrc::BitstreamKind;
using tlrc::BufferOwnership;
using tlrc::ChecksumPolicy;
using tlrc::CodecAlgorithm;
using tlrc::CodecExecutionKind;
using tlrc::CodecOptions;
using tlrc::CodecRuntimeInfo;
using tlrc::TlrPackageMeta;
using tlrc::TlrPackageContainerInfo;
using tlrc::DecompressSelection;
using tlrc::DataType;
using tlrc::ExecutionMode;
using tlrc::LibraryRunReport;
using tlrc::MemoryLocation;
using tlrc::OwnedBuffer;
using tlrc::PackageLoadOptions;
using tlrc::PackageLoadResult;
using tlrc::PackageLoadStagingMemory;
using tlrc::PackageLoadTarget;
using tlrc::PackagePayloadKind;
using tlrc::PackageSaveOptions;
using tlrc::PackageSaveResult;
using tlrc::ReportOptions;
using tlrc::RunMetrics;
using tlrc::SchedulerOptions;
using tlrc::StoredPartKind;
using tlrc::TensorLayout;
using tlrc::TensorPartDescriptor;
using tlrc::TensorPrecision;
using tlrc::TensorTaskMetrics;
using tlrc::VerifyStatus;

struct PyPayloadSegment {
  torch::Tensor buffer;
  std::size_t offset = 0;
  std::size_t host_registration_offset = 0;
  std::size_t host_registration_bytes = 0;
};
struct PyTlrPackage {
  torch::Tensor exp_payload, sm_payload;
  TlrPackageMeta meta;
  std::optional<std::vector<PyPayloadSegment>> exp_segments, sm_segments;
  std::vector<std::size_t> discarded_tensor_indices;
};

struct PyPayloadDestinations {
  std::vector<PyPayloadSegment> exp_segments, sm_segments;
  std::vector<std::size_t> discarded_tensor_indices;
};

struct PyTorchPackageBufferState {
  torch::Tensor exp_payload;
  torch::Tensor sm_payload;
};

struct CompressBindingResult {
  PyTlrPackage package;
  std::optional<LibraryRunReport> report;
};

struct PyPackageLoadResult {
  PyTlrPackage package;
  double total_wall_ms = 0.0;
  double meta_read_ms = 0.0;
  double payload_read_ms = 0.0;
  double host_to_device_ms = 0.0;
  double device_alloc_ms = 0.0;
  double staging_alloc_ms = 0.0;
  double staging_free_ms = 0.0;
  double event_create_ms = 0.0;
  double event_destroy_ms = 0.0;
  double payload_open_ms = 0.0;
  double exp_payload_read_ms = 0.0;
  double sm_payload_read_ms = 0.0;
  double exp_host_to_device_ms = 0.0;
  double sm_host_to_device_ms = 0.0;
  std::size_t exp_bytes = 0;
  std::size_t sm_bytes = 0;
  std::size_t meta_bytes = 0;
  std::size_t effective_staging_chunk_bytes = 0;
  std::size_t staging_slot_count = 0;
  std::size_t payload_chunk_count = 0;
  std::size_t exp_payload_chunk_count = 0;
  std::size_t sm_payload_chunk_count = 0;
};

struct PyPackageSaveResult {
  double total_wall_ms = 0.0;
  double meta_write_ms = 0.0;
  double payload_write_ms = 0.0;
  double device_to_host_ms = 0.0;
  std::size_t file_bytes = 0;
  std::size_t meta_bytes = 0;
  std::size_t exp_bytes = 0;
  std::size_t sm_bytes = 0;
  std::size_t payload_chunk_count = 0;
};

void check_cuda(cudaError_t status, const char* context);
torch::ScalarType scalar_type_for_precision(TensorPrecision precision);
TensorPrecision precision_for_tensor(const torch::Tensor& tensor);
MemoryLocation memory_location_for_tensor(const torch::Tensor& tensor);
int current_cuda_device();
int gpu_for_tensor(const torch::Tensor& tensor);
MemoryLocation parse_output_location(const std::string& output_location);
torch::Device torch_device_for_location(MemoryLocation location, int gpu);
std::vector<int64_t> sizes_from_layout(const TensorLayout& layout);
std::vector<int64_t> strides_from_layout(const TensorLayout& layout);
TensorLayout layout_for_tensor(const torch::Tensor& tensor);
std::size_t byte_size_for_tensor_layout(
    TensorPrecision precision,
    const TensorLayout& layout);
std::uint8_t* byte_ptr(torch::Tensor& tensor);
const std::uint8_t* byte_ptr(const torch::Tensor& tensor);
torch::Tensor owned_buffer_to_tensor(OwnedBuffer& buffer, int gpu);
std::shared_ptr<PyTorchPackageBufferState> make_torch_package_buffer_state();
tlrc::PackageBufferAllocator make_torch_package_buffer_allocator(
    const std::shared_ptr<PyTorchPackageBufferState>& state,
    int gpu);
bool has_torch_package_buffers(
    const std::shared_ptr<PyTorchPackageBufferState>& state);
PyTlrPackage package_from_result_buffers(
    tlrc::TlrPackage& package,
    int gpu,
    const std::shared_ptr<PyTorchPackageBufferState>& torch_buffers);
PyPackageLoadResult package_load_result_to_python(
    PackageLoadResult&& result,
    int gpu,
    const std::shared_ptr<PyTorchPackageBufferState>& torch_buffers = nullptr);
PyPackageSaveResult package_save_result_to_python(
    const PackageSaveResult& result);

CompressBindingResult compress_entries_to_package(
    const py::object& entries,
    const py::object& layer_names,
    const CodecOptions& codec_opts,
    const SchedulerOptions& scheduler_opts,
    MemoryLocation output_location,
    bool generate_report,
    CompressionMode compression_mode, const py::object& destination_allocator = py::none());

py::list decompress_package_to_entries(
    const PyTlrPackage& package,
    const DecompressSelection& selection,
    const py::object& outputs,
    const SchedulerOptions& scheduler_opts,
    bool generate_report,
    std::optional<LibraryRunReport>* report_out);

tlrc::TlrPackage package_to_core_view(
    const PyTlrPackage&, std::optional<int>& gpu);

template <typename Enum>
void bind_basic_enum(
    py::module_& m,
    const char* name,
    std::initializer_list<std::pair<const char*, Enum>> values) {
  auto e = py::enum_<Enum>(m, name);
  for (const auto& [label, value] : values) {
    e.value(label, value);
  }
  e.export_values();
}

} // namespace tlrc::python
