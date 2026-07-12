#include "nvcomp_codec.h"
#include "common/cuda_utils.h"
#include "common/device_scalar.h"
#include "nvcomp_codec/common/codec_internal.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

namespace tensor_cucomp {

[[noreturn]] void throw_invalid(const std::string& msg) {
  throw std::invalid_argument("[nvcomp_codec] " + msg);
}

[[noreturn]] void throw_runtime(const std::string& msg) {
  throw std::runtime_error("[nvcomp_codec] " + msg);
}

void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw_runtime(std::string(msg) + ": " + cudaGetErrorString(err));
  }
}

DeviceSizeValue::DeviceSizeValue(cudaStream_t stream, std::size_t host_value) {
  stream_ = stream;
  check_cuda(cudaGetDevice(&device_),
             "cudaGetDevice failed for device size buffer");
  check_cuda(cudaMallocAsync(&ptr_, sizeof(std::size_t), stream_),
             "cudaMallocAsync device size buffer failed");
  try {
    common::write_device_size_value_async(ptr_, host_value, stream_);
  } catch (...) {
    if (cudaFreeAsync(ptr_, stream_) != cudaSuccess) {
      cudaGetLastError();
    }
    ptr_ = nullptr;
    throw;
  }
}

DeviceSizeValue::~DeviceSizeValue() {
  reset();
}

DeviceSizeValue::DeviceSizeValue(DeviceSizeValue&& other) noexcept
    : ptr_(other.ptr_), stream_(other.stream_), device_(other.device_) {
  other.ptr_ = nullptr;
  other.stream_ = nullptr;
  other.device_ = -1;
}

DeviceSizeValue& DeviceSizeValue::operator=(DeviceSizeValue&& other) noexcept {
  if (this == &other) return *this;
  reset();
  ptr_ = other.ptr_;
  stream_ = other.stream_;
  device_ = other.device_;
  other.ptr_ = nullptr;
  other.stream_ = nullptr;
  other.device_ = -1;
  return *this;
}

DeviceSizeValue DeviceSizeValue::allocate_empty(cudaStream_t stream) {
  DeviceSizeValue value;
  value.stream_ = stream;
  check_cuda(cudaGetDevice(&value.device_),
             "cudaGetDevice failed for device size buffer");
  check_cuda(cudaMallocAsync(&value.ptr_, sizeof(std::size_t), stream),
             "cudaMallocAsync device size buffer failed");
  return value;
}

void DeviceSizeValue::reset() noexcept {
  if (ptr_ != nullptr) {
    common::ScopedDeviceNoThrow scoped_device(device_);
    if (scoped_device.ready() &&
        cudaFreeAsync(ptr_, stream_) != cudaSuccess) {
      cudaGetLastError();
    }
  }
  ptr_ = nullptr;
  stream_ = nullptr;
  device_ = -1;
}

size_t* DeviceSizeValue::get() const {
  return ptr_;
}

std::size_t DeviceSizeValue::copy_to_host() const {
  std::size_t host_value = 0;
  check_cuda(cudaMemcpy(&host_value, ptr_, sizeof(std::size_t), cudaMemcpyDeviceToHost),
             "cudaMemcpy device->host size failed");
  return host_value;
}

std::string lower_ascii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

nvcompType_t to_nvcomp_type(DataType t) {
  switch (t) {
    case DataType::CHAR: return NVCOMP_TYPE_CHAR;
#ifdef NVCOMP_TYPE_UCHAR
    case DataType::UCHAR: return NVCOMP_TYPE_UCHAR;
#else
    case DataType::UCHAR: return NVCOMP_TYPE_CHAR;
#endif
    case DataType::SHORT: return NVCOMP_TYPE_SHORT;
#ifdef NVCOMP_TYPE_USHORT
    case DataType::USHORT: return NVCOMP_TYPE_USHORT;
#else
    case DataType::USHORT: return NVCOMP_TYPE_SHORT;
#endif
    case DataType::INT: return NVCOMP_TYPE_INT;
#ifdef NVCOMP_TYPE_UINT
    case DataType::UINT: return NVCOMP_TYPE_UINT;
#else
    case DataType::UINT: return NVCOMP_TYPE_INT;
#endif
    case DataType::LONGLONG: return NVCOMP_TYPE_LONGLONG;
#ifdef NVCOMP_TYPE_ULONGLONG
    case DataType::ULONGLONG: return NVCOMP_TYPE_ULONGLONG;
#else
    case DataType::ULONGLONG: return NVCOMP_TYPE_LONGLONG;
#endif
#ifdef NVCOMP_TYPE_FLOAT16
    case DataType::FLOAT16: return NVCOMP_TYPE_FLOAT16;
#else
    case DataType::FLOAT16: return NVCOMP_TYPE_BITS;
#endif
  }
  throw_runtime("unsupported DataType -> nvcompType_t mapping");
}

nvcomp::ChecksumPolicy to_checksum_policy(ChecksumPolicy mode) {
  switch (mode) {
    case ChecksumPolicy::NO_CHECKSUM:
      return nvcomp::ChecksumPolicy::NoComputeNoVerify;
    case ChecksumPolicy::COMPUTE_AND_VERIFY:
      return nvcomp::ChecksumPolicy::ComputeAndVerify;
  }
  return nvcomp::ChecksumPolicy::NoComputeNoVerify;
}

nvcomp::BitstreamKind to_bitstream_kind(BitstreamKind mode) {
  switch (mode) {
    case BitstreamKind::NVCOMP_NATIVE:
      return nvcomp::BitstreamKind::NVCOMP_NATIVE;
    case BitstreamKind::RAW:
      return nvcomp::BitstreamKind::RAW;
  }
  return nvcomp::BitstreamKind::NVCOMP_NATIVE;
}

nvcompDecompressBackend_t to_backend(const std::string& backend_str) {
  const std::string s = lower_ascii(backend_str);
  if (s.empty() || s == "default" || s == "cuda" || s == "gpu") {
    return NVCOMP_DECOMPRESS_BACKEND_DEFAULT;
  }
#ifdef NVCOMP_DECOMPRESS_BACKEND_HARDWARE
  if (s == "hw" || s == "hardware" || s == "de") return NVCOMP_DECOMPRESS_BACKEND_HARDWARE;
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_CPU
  if (s == "cpu") return NVCOMP_DECOMPRESS_BACKEND_CPU;
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_HYBRID
  if (s == "hybrid") return NVCOMP_DECOMPRESS_BACKEND_HYBRID;
#endif
  throw_invalid(
      "unsupported decompress_backend string: " + backend_str +
      " (expected default/cuda/gpu"
#ifdef NVCOMP_DECOMPRESS_BACKEND_HARDWARE
      ", hardware/hw/de"
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_CPU
      ", cpu"
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_HYBRID
      ", hybrid"
#endif
      ")");
}

nvcompANSType_t to_ans_type(ANSCompressionType t) {
  switch (t) {
    case ANSCompressionType::AUTO:
    case ANSCompressionType::RANS:
      return nvcomp_rANS;
  }
  return nvcomp_rANS;
}

std::unique_ptr<nvcomp::nvcompManagerBase> make_manager(
    const CodecOptions& opts,
    cudaStream_t stream) {
  const auto checksum = to_checksum_policy(opts.checksum_mode);
  const auto bitstream = to_bitstream_kind(opts.bitstream_mode);
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
  const auto backend = to_backend(opts.decompress_backend);
#endif

  switch (opts.algorithm) {
    case CodecAlgorithm::ANS: {
      nvcompBatchedANSCompressOpts_t copt = nvcompBatchedANSCompressDefaultOpts;
      nvcompBatchedANSDecompressOpts_t dopt = nvcompBatchedANSDecompressDefaultOpts;
      copt.type = to_ans_type(opts.ans_scheme);
      copt.data_type = to_nvcomp_type(opts.data_type);
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      dopt.backend = backend;
#endif
      return std::make_unique<nvcomp::ANSManager>(
          opts.chunk_size, copt, dopt, stream, checksum, bitstream);
    }

    case CodecAlgorithm::BITCOMP: {
      nvcompBatchedBitcompCompressOpts_t copt = nvcompBatchedBitcompCompressDefaultOpts;
      nvcompBatchedBitcompDecompressOpts_t dopt = nvcompBatchedBitcompDecompressDefaultOpts;
      copt.data_type = to_nvcomp_type(opts.data_type);
#ifdef nvcompBatchedBitcompAlgorithmDefault
      copt.algorithm = static_cast<nvcompBatchedBitcompAlgorithm_t>(opts.bitcomp_algorithm);
#else
      copt.algorithm = opts.bitcomp_algorithm;
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      dopt.backend = backend;
#endif
      return std::make_unique<nvcomp::BitcompManager>(
          opts.chunk_size, copt, dopt, stream, checksum, bitstream);
    }

    case CodecAlgorithm::CASCADED: {
      nvcompBatchedCascadedCompressOpts_t copt = nvcompBatchedCascadedCompressDefaultOpts;
      nvcompBatchedCascadedDecompressOpts_t dopt = nvcompBatchedCascadedDecompressDefaultOpts;
      copt.internal_chunk_bytes = static_cast<size_t>(opts.cascaded_internal_chunk_bytes);
      copt.type = to_nvcomp_type(opts.data_type);
      copt.num_RLEs = opts.cascaded_rles;
      copt.num_deltas = opts.cascaded_deltas;
      copt.use_bp = opts.cascaded_use_bp;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      dopt.backend = backend;
#endif
      return std::make_unique<nvcomp::CascadedManager>(
          opts.chunk_size, copt, dopt, stream, checksum, bitstream);
    }

    case CodecAlgorithm::GDEFLATE: {
      nvcompBatchedGdeflateCompressOpts_t copt = nvcompBatchedGdeflateCompressDefaultOpts;
      nvcompBatchedGdeflateDecompressOpts_t dopt = nvcompBatchedGdeflateDecompressDefaultOpts;
#ifdef nvcompBatchedGdeflateAlgorithmDefault
      copt.algorithm = static_cast<nvcompBatchedGdeflateAlgorithm_t>(opts.gdeflate_algorithm);
#else
      copt.algorithm = opts.gdeflate_algorithm;
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      dopt.backend = backend;
#endif
      return std::make_unique<nvcomp::GdeflateManager>(
          opts.chunk_size, copt, dopt, stream, checksum, bitstream);
    }

    case CodecAlgorithm::DEFLATE: {
      nvcompBatchedDeflateCompressOpts_t copt = nvcompBatchedDeflateCompressDefaultOpts;
      nvcompBatchedDeflateDecompressOpts_t dopt = nvcompBatchedDeflateDecompressDefaultOpts;
#ifdef nvcompBatchedDeflateAlgorithmDefault
      copt.algorithm = static_cast<nvcompBatchedDeflateAlgorithm_t>(opts.deflate_algorithm);
#else
      copt.algorithm = opts.deflate_algorithm;
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      dopt.backend = backend;
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_HARDWARE
      dopt.sort_before_hw_decompress = opts.sort_before_hw_decompress;
#endif
      return std::make_unique<nvcomp::DeflateManager>(
          opts.chunk_size, copt, dopt, stream, checksum, bitstream);
    }

    case CodecAlgorithm::LZ4: {
      nvcompBatchedLZ4CompressOpts_t copt = nvcompBatchedLZ4CompressDefaultOpts;
      nvcompBatchedLZ4DecompressOpts_t dopt = nvcompBatchedLZ4DecompressDefaultOpts;
      copt.data_type = to_nvcomp_type(opts.data_type);
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      dopt.backend = backend;
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_HARDWARE
      dopt.sort_before_hw_decompress = opts.sort_before_hw_decompress;
#endif
      return std::make_unique<nvcomp::LZ4Manager>(
          opts.chunk_size, copt, dopt, stream, checksum, bitstream);
    }

    case CodecAlgorithm::SNAPPY: {
      nvcompBatchedSnappyCompressOpts_t copt = nvcompBatchedSnappyCompressDefaultOpts;
      nvcompBatchedSnappyDecompressOpts_t dopt = nvcompBatchedSnappyDecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      dopt.backend = backend;
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_HARDWARE
      dopt.sort_before_hw_decompress = opts.sort_before_hw_decompress;
#endif
      return std::make_unique<nvcomp::SnappyManager>(
          opts.chunk_size, copt, dopt, stream, checksum, bitstream);
    }

    case CodecAlgorithm::ZSTD: {
      nvcompBatchedZstdCompressOpts_t copt = nvcompBatchedZstdCompressDefaultOpts;
      nvcompBatchedZstdDecompressOpts_t dopt = nvcompBatchedZstdDecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      dopt.backend = backend;
#endif
      return std::make_unique<nvcomp::ZstdManager>(
          opts.chunk_size, copt, dopt, stream, checksum, bitstream);
    }
  }

  throw_runtime("unknown codec algorithm");
}

std::string codec_algorithm_to_string(CodecAlgorithm t) {
  switch (t) {
    case CodecAlgorithm::ANS: return "ans";
    case CodecAlgorithm::BITCOMP: return "bitcomp";
    case CodecAlgorithm::CASCADED: return "cascaded";
    case CodecAlgorithm::GDEFLATE: return "gdeflate";
    case CodecAlgorithm::DEFLATE: return "deflate";
    case CodecAlgorithm::LZ4: return "lz4";
    case CodecAlgorithm::SNAPPY: return "snappy";
    case CodecAlgorithm::ZSTD: return "zstd";
  }
  throw_runtime("unknown codec algorithm");
}

CodecAlgorithm codec_algorithm_from_string(const std::string& s) {
  const std::string v = lower_ascii(s);
  if (v == "ans") return CodecAlgorithm::ANS;
  if (v == "bitcomp") return CodecAlgorithm::BITCOMP;
  if (v == "cascaded") return CodecAlgorithm::CASCADED;
  if (v == "gdeflate") return CodecAlgorithm::GDEFLATE;
  if (v == "deflate") return CodecAlgorithm::DEFLATE;
  if (v == "lz4") return CodecAlgorithm::LZ4;
  if (v == "snappy") return CodecAlgorithm::SNAPPY;
  if (v == "zstd") return CodecAlgorithm::ZSTD;
  throw_runtime("unsupported codec algorithm string: " + s);
}

std::string data_type_to_string(DataType t) {
  switch (t) {
    case DataType::CHAR: return "char";
    case DataType::UCHAR: return "uchar";
    case DataType::SHORT: return "short";
    case DataType::USHORT: return "ushort";
    case DataType::INT: return "int";
    case DataType::UINT: return "uint";
    case DataType::LONGLONG: return "longlong";
    case DataType::ULONGLONG: return "ulonglong";
    case DataType::FLOAT16: return "float16";
  }
  throw_runtime("unknown data type");
}

DataType data_type_from_string(const std::string& s) {
  const std::string v = lower_ascii(s);
  if (v == "char" || v == "int8") return DataType::CHAR;
  if (v == "uchar" || v == "uint8") return DataType::UCHAR;
  if (v == "short" || v == "int16") return DataType::SHORT;
  if (v == "ushort" || v == "uint16") return DataType::USHORT;
  if (v == "int" || v == "int32") return DataType::INT;
  if (v == "uint" || v == "uint32") return DataType::UINT;
  if (v == "longlong" || v == "int64") return DataType::LONGLONG;
  if (v == "ulonglong" || v == "uint64") return DataType::ULONGLONG;
  if (v == "float16" || v == "half") return DataType::FLOAT16;
  throw_runtime("unsupported data type string: " + s);
}

std::string checksum_policy_to_string(ChecksumPolicy mode) {
  switch (mode) {
    case ChecksumPolicy::NO_CHECKSUM: return "none";
    case ChecksumPolicy::COMPUTE_AND_VERIFY: return "compute_and_verify";
  }
  throw_runtime("unknown checksum policy");
}

ChecksumPolicy checksum_policy_from_string(const std::string& s) {
  const std::string v = lower_ascii(s);
  if (v == "none" || v == "no_checksum") return ChecksumPolicy::NO_CHECKSUM;
  if (v == "compute_and_verify" || v == "compute_verify") {
    return ChecksumPolicy::COMPUTE_AND_VERIFY;
  }
  throw_runtime("unsupported checksum policy string: " + s);
}

std::string bitstream_kind_to_string(BitstreamKind mode) {
  switch (mode) {
    case BitstreamKind::NVCOMP_NATIVE: return "nvcomp_native";
    case BitstreamKind::RAW: return "raw";
  }
  throw_runtime("unknown bitstream kind");
}

BitstreamKind bitstream_kind_from_string(const std::string& s) {
  const std::string v = lower_ascii(s);
  if (v == "nvcomp_native" || v == "native") return BitstreamKind::NVCOMP_NATIVE;
  if (v == "raw") return BitstreamKind::RAW;
  throw_runtime("unsupported bitstream kind string: " + s);
}

std::string ans_scheme_to_string(ANSCompressionType mode) {
  switch (mode) {
    case ANSCompressionType::AUTO: return "auto";
    case ANSCompressionType::RANS: return "rans";
  }
  throw_runtime("unknown ANS scheme");
}

ANSCompressionType ans_scheme_from_string(const std::string& s) {
  const std::string v = lower_ascii(s);
  if (v == "auto" || v == "default") return ANSCompressionType::AUTO;
  if (v == "rans") return ANSCompressionType::RANS;
  throw_runtime("unsupported ANS scheme string: " + s);
}

std::string batched_codec_backend_to_string(BatchedCodecBackend b) {
  switch (b) {
    case BatchedCodecBackend::HIGH_LEVEL:
      return "HIGH_LEVEL";
    case BatchedCodecBackend::LOW_LEVEL:
      return "LOW_LEVEL";
  }
  throw_runtime("unknown batched codec backend");
}

} // namespace tensor_cucomp

