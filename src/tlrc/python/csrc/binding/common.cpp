#include "common.h"

#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace tlrc::python {
namespace {

void free_owned_buffer_for_tensor_noexcept(OwnedBuffer& buffer, int gpu) noexcept {
  int restore_device = -1;
  bool switched = false;
  if (buffer.location == MemoryLocation::DEVICE && gpu >= 0) {
    if (cudaGetDevice(&restore_device) == cudaSuccess) {
      if (restore_device != gpu) {
        if (cudaSetDevice(gpu) == cudaSuccess) {
          switched = true;
        } else {
          cudaGetLastError();
        }
      }
    } else {
      cudaGetLastError();
    }
  }

  try {
    tlrc::free_owned_buffer(buffer);
  } catch (...) {
  }

  if (switched) {
    if (cudaSetDevice(restore_device) != cudaSuccess) {
      cudaGetLastError();
    }
  }
}

torch::Tensor allocate_torch_uint8_buffer(std::size_t bytes, int gpu) {
  if (bytes > static_cast<std::size_t>(std::numeric_limits<int64_t>::max())) {
    throw std::runtime_error("Package payload is too large to expose as a torch tensor.");
  }
  return torch::empty(
      {static_cast<int64_t>(bytes)},
      torch::TensorOptions()
          .dtype(torch::kUInt8)
          .device(torch::Device(torch::kCUDA, gpu)));
}

} // namespace

void check_cuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(context) + ": " + cudaGetErrorString(status));
  }
}

torch::ScalarType scalar_type_for_precision(TensorPrecision precision) {
  switch (precision) {
    case TensorPrecision::FP32: return torch::kFloat32;
    case TensorPrecision::FP16: return torch::kFloat16;
    case TensorPrecision::BF16: return torch::kBFloat16;
    case TensorPrecision::FP8_E5M2: return at::ScalarType::Float8_e5m2;
    case TensorPrecision::FP8_E4M3FN: return at::ScalarType::Float8_e4m3fn;
    case TensorPrecision::INT8: return torch::kInt8;
  }
  throw std::runtime_error("Unsupported TensorPrecision value.");
}

TensorPrecision precision_for_tensor(const torch::Tensor& tensor) {
  if (tensor.scalar_type() == torch::kInt8) return TensorPrecision::INT8;
  if (tensor.scalar_type() == torch::kFloat32) {
    return TensorPrecision::FP32;
  }
  if (tensor.scalar_type() == torch::kFloat16) {
    return TensorPrecision::FP16;
  }
  if (tensor.scalar_type() == torch::kBFloat16) {
    return TensorPrecision::BF16;
  }
  if (tensor.scalar_type() == at::ScalarType::Float8_e5m2) {
    return TensorPrecision::FP8_E5M2;
  }
  if (tensor.scalar_type() == at::ScalarType::Float8_e4m3fn) {
    return TensorPrecision::FP8_E4M3FN;
  }
  throw std::runtime_error(
      "Supported dtypes: float32, float16, bfloat16, float8_e5m2, float8_e4m3fn, int8 (NONE/DIRECT).");
}

MemoryLocation memory_location_for_tensor(const torch::Tensor& tensor) {
  return tensor.is_cuda() ? MemoryLocation::DEVICE : MemoryLocation::HOST;
}

int current_cuda_device() {
  int device = 0;
  check_cuda(cudaGetDevice(&device), "cudaGetDevice");
  return device;
}

int gpu_for_tensor(const torch::Tensor& tensor) {
  if (tensor.is_cuda()) {
    return tensor.get_device();
  }
  return current_cuda_device();
}

MemoryLocation parse_output_location(const std::string& output_location) {
  if (output_location == "cpu" || output_location == "host") {
    return MemoryLocation::HOST;
  }
  if (output_location == "cuda" || output_location == "device" ||
      output_location == "gpu") {
    return MemoryLocation::DEVICE;
  }
  throw std::runtime_error("Unsupported output_location: " + output_location);
}

torch::Device torch_device_for_location(MemoryLocation location, int gpu) {
  if (location == MemoryLocation::HOST) {
    return torch::Device(torch::kCPU);
  }
  return torch::Device(torch::kCUDA, gpu);
}

std::vector<int64_t> sizes_from_layout(const TensorLayout& layout) {
  std::vector<int64_t> sizes;
  sizes.reserve(static_cast<std::size_t>(layout.rank));
  for (int i = 0; i < layout.rank; ++i) {
    sizes.push_back(layout.sizes[static_cast<std::size_t>(i)]);
  }
  return sizes;
}

std::vector<int64_t> strides_from_layout(const TensorLayout& layout) {
  std::vector<int64_t> strides;
  strides.reserve(static_cast<std::size_t>(layout.rank));
  for (int i = 0; i < layout.rank; ++i) {
    strides.push_back(layout.strides[static_cast<std::size_t>(i)]);
  }
  return strides;
}

TensorLayout layout_for_tensor(const torch::Tensor& tensor) {
  const auto rank = tensor.dim();
  if (rank < 0 || rank > TensorLayout::kMaxRank) {
    throw std::runtime_error("Only tensors with rank 0..8 are supported.");
  }

  TensorLayout layout;
  layout.rank = static_cast<int>(rank);
  layout.storage_offset = tensor.storage_offset();
  layout.is_contiguous = tensor.is_contiguous();
  for (int64_t i = 0; i < rank; ++i) {
    layout.sizes[static_cast<std::size_t>(i)] = tensor.size(i);
    layout.strides[static_cast<std::size_t>(i)] = tensor.stride(i);
  }
  return layout;
}

std::size_t byte_size_for_tensor_layout(
    TensorPrecision precision,
    const TensorLayout& layout) {
  const std::size_t element_bytes =
      tlrc::storage_element_size(precision);
  const std::size_t storage_elements = layout.required_storage_elems();
  if (storage_elements != 0 &&
      element_bytes >
          std::numeric_limits<std::size_t>::max() / storage_elements) {
    throw std::overflow_error("Tensor storage byte size overflows size_t.");
  }
  return element_bytes * storage_elements;
}

std::uint8_t* byte_ptr(torch::Tensor& tensor) {
  return static_cast<std::uint8_t*>(tensor.data_ptr());
}

const std::uint8_t* byte_ptr(const torch::Tensor& tensor) {
  return static_cast<const std::uint8_t*>(tensor.data_ptr());
}

torch::Tensor owned_buffer_to_tensor(OwnedBuffer& buffer, int gpu) {
  if (buffer.bytes >
      static_cast<std::size_t>(std::numeric_limits<int64_t>::max())) {
    throw std::runtime_error(
        "Package payload is too large to expose as a torch tensor.");
  }
  if (buffer.bytes == 0) {
    const MemoryLocation location = buffer.location;
    const int host_pinned = buffer.host_pinned;
    if (buffer.ptr != nullptr || buffer.bytes != 0 || buffer.owner) {
      free_owned_buffer_for_tensor_noexcept(buffer, gpu);
      buffer.ptr = nullptr;
      buffer.bytes = 0;
      buffer.host_pinned = 0;
      buffer.owner.reset();
    }
    return torch::empty(
        {0},
        torch::TensorOptions()
            .dtype(torch::kUInt8)
            .device(torch_device_for_location(location, gpu))
            .pinned_memory(
                location == MemoryLocation::HOST && host_pinned != 0));
  }
  if (buffer.ptr == nullptr) {
    throw std::runtime_error(
        "Internal error: non-empty OwnedBuffer has a null data pointer.");
  }

  if (buffer.location == MemoryLocation::DEVICE &&
      buffer.ownership == BufferOwnership::LIBRARY) {
    throw std::runtime_error(
        "Internal error: refusing to expose a library-owned CUDA OwnedBuffer "
        "as a Python tensor. DEVICE package payloads returned to Python must "
        "be allocated by the PyTorch package buffer allocator.");
  }

  auto* transferred = new OwnedBuffer(buffer);
  // Transfer ownership before constructing the shared control block or the
  // TensorImpl. Both operations may allocate and throw. Once the source is
  // cleared, every exceptional path has exactly one owner: the shared_ptr
  // constructor invokes its deleter if control-block allocation fails, and
  // the shared_ptr itself owns the buffer if torch::from_blob fails.
  buffer.ptr = nullptr;
  buffer.bytes = 0;
  buffer.ownership = BufferOwnership::EXTERNAL;
  buffer.device = -1;
  buffer.host_pinned = 0;
  buffer.owner.reset();

  auto owned = std::shared_ptr<OwnedBuffer>(
      transferred,
      [gpu](OwnedBuffer* buf) {
        if (buf != nullptr) {
          if (buf->ptr != nullptr || buf->bytes != 0 || buf->owner) {
            free_owned_buffer_for_tensor_noexcept(*buf, gpu);
          }
          delete buf;
        }
      });
  auto options = torch::TensorOptions()
                      .dtype(torch::kUInt8)
                      .device(torch_device_for_location(owned->location, gpu));

  auto deleter = [owned, gpu](void*) mutable {
    if (owned->ptr != nullptr || owned->bytes != 0) {
      free_owned_buffer_for_tensor_noexcept(*owned, gpu);
      owned->ptr = nullptr;
      owned->bytes = 0;
    }
  };

  auto tensor = torch::from_blob(
      owned->ptr,
      {static_cast<int64_t>(owned->bytes)},
      deleter,
      options);
  return tensor;
}

std::shared_ptr<PyTorchPackageBufferState> make_torch_package_buffer_state() {
  return std::make_shared<PyTorchPackageBufferState>();
}

tlrc::PackageBufferAllocator make_torch_package_buffer_allocator(
    const std::shared_ptr<PyTorchPackageBufferState>& state,
    int gpu) {
  if (!state) {
    throw std::runtime_error("Torch package buffer state must not be null.");
  }
  if (gpu < 0) {
    throw std::runtime_error("Torch package buffer allocator requires a CUDA device ordinal.");
  }
  return [state, gpu](
             PackagePayloadKind kind,
             std::size_t bytes,
             MemoryLocation location) -> OwnedBuffer {
    if (location != MemoryLocation::DEVICE) {
      throw std::runtime_error("Torch package buffer allocator only supports DEVICE buffers.");
    }
    torch::Tensor tensor = allocate_torch_uint8_buffer(bytes, gpu);
    OwnedBuffer out;
    out.ptr = (bytes == 0) ? nullptr : tensor.data_ptr();
    out.bytes = bytes;
    out.location = MemoryLocation::DEVICE;
    out.ownership = BufferOwnership::EXTERNAL;
    out.device = gpu;
    out.host_pinned = 0;
    if (kind == PackagePayloadKind::EXP) {
      state->exp_payload = std::move(tensor);
    } else if (kind == PackagePayloadKind::SM) {
      state->sm_payload = std::move(tensor);
    } else {
      throw std::runtime_error("Unsupported PackagePayloadKind value.");
    }
    return out;
  };
}

bool has_torch_package_buffers(
    const std::shared_ptr<PyTorchPackageBufferState>& state) {
  return state && state->exp_payload.defined() && state->sm_payload.defined();
}

void validate_torch_package_buffer(
    const OwnedBuffer& buffer,
    const torch::Tensor& tensor,
    int gpu,
    const char* field_name) {
  if (!tensor.defined() || tensor.scalar_type() != torch::kUInt8 ||
      !tensor.is_contiguous()) {
    throw std::runtime_error(
        std::string("Internal error: ") + field_name +
        " must be a contiguous torch.uint8 tensor.");
  }
  if (!tensor.is_cuda() || tensor.get_device() != gpu) {
    throw std::runtime_error(
        std::string("Internal error: ") + field_name +
        " was allocated on the wrong CUDA device.");
  }
  if (buffer.location != MemoryLocation::DEVICE ||
      buffer.ownership != BufferOwnership::EXTERNAL ||
      buffer.device != gpu) {
    throw std::runtime_error(
        std::string("Internal error: core ") + field_name +
        " does not describe the PyTorch-owned CUDA allocation.");
  }
  if (tensor.numel() < 0 ||
      static_cast<std::size_t>(tensor.numel()) != buffer.bytes) {
    throw std::runtime_error(
        std::string("Internal error: ") + field_name +
        " byte size does not match the core package buffer.");
  }
  if (buffer.bytes != 0 && tensor.data_ptr() != buffer.ptr) {
    throw std::runtime_error(
        std::string("Internal error: ") + field_name +
        " pointer does not match the core package buffer.");
  }
}

PyTlrPackage package_from_result_buffers(
    tlrc::TlrPackage& package,
    int gpu,
    const std::shared_ptr<PyTorchPackageBufferState>& torch_buffers) {
  PyTlrPackage out;
  if (has_torch_package_buffers(torch_buffers)) {
    validate_torch_package_buffer(
        package.exp_payload,
        torch_buffers->exp_payload,
        gpu,
        "EXP payload");
    validate_torch_package_buffer(
        package.sm_payload,
        torch_buffers->sm_payload,
        gpu,
        "SM payload");
    out.exp_payload = torch_buffers->exp_payload;
    out.sm_payload = torch_buffers->sm_payload;
  } else {
    out.exp_payload = owned_buffer_to_tensor(package.exp_payload, gpu);
    out.sm_payload = owned_buffer_to_tensor(package.sm_payload, gpu);
  }
  auto segments = [&](std::optional<std::vector<PayloadSegment>>& source,
                      std::optional<std::vector<PyPayloadSegment>>& target) {
    if (!source) return;
    target.emplace();
    target->reserve(source->size());
    for (auto& part : *source) {
      // Segments are borrowed views. Transfer the shared owner, never assume
      // ownership of a callback's allocation merely from its raw pointer.
      part.buffer.ownership = BufferOwnership::EXTERNAL;
      target->push_back({owned_buffer_to_tensor(part.buffer, gpu), part.offset,
                        part.host_registration_offset, part.host_registration_bytes});
    }
  };
  segments(package.exp_segments, out.exp_segments);
  segments(package.sm_segments, out.sm_segments);
  out.discarded_tensor_indices = package.discarded_tensor_indices;
  out.meta = package.meta;
  return out;
}

PyPackageLoadResult package_load_result_to_python(
    PackageLoadResult&& result,
    int gpu,
    const std::shared_ptr<PyTorchPackageBufferState>& torch_buffers) {
  PyPackageLoadResult out;
  try {
    out.package = package_from_result_buffers(result.package, gpu, torch_buffers);
  } catch (...) {
    tlrc::free_tlr_package(result.package);
    throw;
  }
  result.package.meta = TlrPackageMeta{};
  out.total_wall_ms = result.total_wall_ms;
  out.meta_read_ms = result.meta_read_ms;
  out.payload_read_ms = result.payload_read_ms;
  out.host_to_device_ms = result.host_to_device_ms;
  out.device_alloc_ms = result.device_alloc_ms;
  out.staging_alloc_ms = result.staging_alloc_ms;
  out.staging_free_ms = result.staging_free_ms;
  out.event_create_ms = result.event_create_ms;
  out.event_destroy_ms = result.event_destroy_ms;
  out.payload_open_ms = result.payload_open_ms;
  out.exp_payload_read_ms = result.exp_payload_read_ms;
  out.sm_payload_read_ms = result.sm_payload_read_ms;
  out.exp_host_to_device_ms = result.exp_host_to_device_ms;
  out.sm_host_to_device_ms = result.sm_host_to_device_ms;
  out.exp_bytes = result.exp_bytes;
  out.sm_bytes = result.sm_bytes;
  out.meta_bytes = result.meta_bytes;
  out.effective_staging_chunk_bytes = result.effective_staging_chunk_bytes;
  out.staging_slot_count = result.staging_slot_count;
  out.payload_chunk_count = result.payload_chunk_count;
  out.exp_payload_chunk_count = result.exp_payload_chunk_count;
  out.sm_payload_chunk_count = result.sm_payload_chunk_count;
  return out;
}

PyPackageSaveResult package_save_result_to_python(
    const PackageSaveResult& result) {
  PyPackageSaveResult out;
  out.total_wall_ms = result.total_wall_ms;
  out.meta_write_ms = result.meta_write_ms;
  out.payload_write_ms = result.payload_write_ms;
  out.device_to_host_ms = result.device_to_host_ms;
  out.file_bytes = result.file_bytes;
  out.meta_bytes = result.meta_bytes;
  out.exp_bytes = result.exp_bytes;
  out.sm_bytes = result.sm_bytes;
  out.payload_chunk_count = result.payload_chunk_count;
  return out;
}

} // namespace tlrc::python

