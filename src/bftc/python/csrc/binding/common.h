#pragma once

#include <bftc/bftc.h>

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

namespace bftc::python {

using bftc::ANSCompressionType;
using bftc::BatchPlannerBatchReport;
using bftc::BatchPlannerReport;
using bftc::BatchedCodecBackend;
using bftc::BitstreamKind;
using bftc::BufferOwnership;
using bftc::ChecksumPolicy;
using bftc::CodecAlgorithm;
using bftc::CodecExecutionKind;
using bftc::CodecOptions;
using bftc::CodecRuntimeInfo;
using bftc::CompressionPackageMeta;
using bftc::CompressionPackageContainerInfo;
using bftc::DecompressSelection;
using bftc::DataType;
using bftc::ExecutionMode;
using bftc::LibraryRunReport;
using bftc::MemoryLocation;
using bftc::OwnedBuffer;
using bftc::PackageLoadOptions;
using bftc::PackageLoadResult;
using bftc::PackageLoadStagingMemory;
using bftc::PackageLoadTarget;
using bftc::PackagePayloadKind;
using bftc::PackageSaveOptions;
using bftc::PackageSaveResult;
using bftc::ReportOptions;
using bftc::RunMetrics;
using bftc::SchedulerOptions;
using bftc::StoredPartKind;
using bftc::TensorLayout;
using bftc::TensorPartDescriptor;
using bftc::TensorPrecision;
using bftc::TensorTaskMetrics;
using bftc::VerifyStatus;

struct PyCompressionPackage {
  torch::Tensor exp_payload;
  torch::Tensor sm_payload;
  CompressionPackageMeta meta;
};

struct PyPayloadSegment {
  torch::Tensor buffer;
  std::size_t offset = 0;
  std::size_t host_registration_offset = 0;
  std::size_t host_registration_bytes = 0;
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
  PyCompressionPackage package;
  std::optional<LibraryRunReport> report;
};

struct PyPackageLoadResult {
  PyCompressionPackage package;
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
bftc::PackageBufferAllocator make_torch_package_buffer_allocator(
    const std::shared_ptr<PyTorchPackageBufferState>& state,
    int gpu);
bool has_torch_package_buffers(
    const std::shared_ptr<PyTorchPackageBufferState>& state);
PyCompressionPackage package_from_result_buffers(
    bftc::CompressionPackage& package,
    int gpu,
    const std::shared_ptr<PyTorchPackageBufferState>& torch_buffers);
PyPackageLoadResult package_load_result_to_python(
    PackageLoadResult&& result,
    int gpu,
    const std::shared_ptr<PyTorchPackageBufferState>& torch_buffers = nullptr);
PyPackageSaveResult package_save_result_to_python(
    const PackageSaveResult& result);
std::optional<int> shared_package_gpu(
    const torch::Tensor& exp,
    const torch::Tensor& sm);

CompressBindingResult compress_entries_to_package(
    const py::object& entries,
    const py::object& layer_names,
    const CodecOptions& codec_opts,
    const SchedulerOptions& scheduler_opts,
    MemoryLocation output_location,
    bool generate_report,
    CompressionMode compression_mode, const py::object& destination_allocator = py::none());

py::list decompress_package_to_entries(
    const PyCompressionPackage& package,
    const DecompressSelection& selection,
    const py::object& outputs,
    const SchedulerOptions& scheduler_opts,
    bool generate_report,
    std::optional<LibraryRunReport>* report_out);

py::list decompress_segments_to_entries(
    const CompressionPackageMeta&, const std::vector<PyPayloadSegment>&,
    const std::vector<PyPayloadSegment>&, const DecompressSelection&, const py::object&,
    const SchedulerOptions&, bool, std::optional<LibraryRunReport>*);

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

} // namespace bftc::python
