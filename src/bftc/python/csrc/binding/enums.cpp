#include "bindings.h"

#include <pybind11/stl.h>

namespace bftc::python {

void bind_enums(py::module_& m) {
  bind_basic_enum<CompressionMode>(m, "CompressionMode",
      {{"NONE", CompressionMode::NONE}, {"EXP", CompressionMode::EXP},
       {"SM", CompressionMode::SM}, {"BOTH", CompressionMode::BOTH},
       {"DIRECT", CompressionMode::DIRECT}});
  bind_basic_enum<CodecAlgorithm>(
      m,
      "CodecAlgorithm",
      {{"ANS", CodecAlgorithm::ANS},
       {"BITCOMP", CodecAlgorithm::BITCOMP},
       {"CASCADED", CodecAlgorithm::CASCADED},
       {"GDEFLATE", CodecAlgorithm::GDEFLATE},
       {"DEFLATE", CodecAlgorithm::DEFLATE},
       {"LZ4", CodecAlgorithm::LZ4},
       {"SNAPPY", CodecAlgorithm::SNAPPY},
       {"ZSTD", CodecAlgorithm::ZSTD}});

  bind_basic_enum<DataType>(
      m,
      "DataType",
      {{"CHAR", DataType::CHAR},
       {"UCHAR", DataType::UCHAR},
       {"SHORT", DataType::SHORT},
       {"USHORT", DataType::USHORT},
       {"INT", DataType::INT},
       {"UINT", DataType::UINT},
       {"LONGLONG", DataType::LONGLONG},
       {"ULONGLONG", DataType::ULONGLONG},
       {"FLOAT16", DataType::FLOAT16},
       {"FLOAT8_E4M3", DataType::FLOAT8_E4M3}});

  bind_basic_enum<ChecksumPolicy>(
      m,
      "ChecksumPolicy",
      {{"NO_CHECKSUM", ChecksumPolicy::NO_CHECKSUM},
       {"COMPUTE_AND_VERIFY", ChecksumPolicy::COMPUTE_AND_VERIFY}});

  bind_basic_enum<BitstreamKind>(
      m,
      "BitstreamKind",
      {{"NVCOMP_NATIVE", BitstreamKind::NVCOMP_NATIVE},
       {"RAW", BitstreamKind::RAW}});

  bind_basic_enum<ANSCompressionType>(
      m,
      "ANSCompressionType",
      {{"AUTO", ANSCompressionType::AUTO},
       {"RANS", ANSCompressionType::RANS}});

  bind_basic_enum<BatchedCodecBackend>(
      m,
      "BatchedCodecBackend",
      {{"HIGH_LEVEL", BatchedCodecBackend::HIGH_LEVEL},
       {"LOW_LEVEL", BatchedCodecBackend::LOW_LEVEL}});

  bind_basic_enum<VerifyStatus>(
      m,
      "VerifyStatus",
      {{"NOT_RUN", VerifyStatus::NOT_RUN},
       {"PASSED", VerifyStatus::PASSED},
       {"FAILED", VerifyStatus::FAILED}});

  bind_basic_enum<ExecutionMode>(
      m,
      "ExecutionMode",
      {{"SEQUENTIAL", ExecutionMode::SEQUENTIAL},
       {"SINGLE_STREAM", ExecutionMode::SINGLE_STREAM},
       {"MULTI_STREAM", ExecutionMode::MULTI_STREAM}});

  bind_basic_enum<PackageLoadTarget>(
      m,
      "PackageLoadTarget",
      {{"HOST_MMAP", PackageLoadTarget::HOST_MMAP},
       {"DEVICE_STAGED", PackageLoadTarget::DEVICE_STAGED}});

  bind_basic_enum<PackageLoadStagingMemory>(
      m,
      "PackageLoadStagingMemory",
      {{"PINNED", PackageLoadStagingMemory::PINNED},
       {"PAGEABLE", PackageLoadStagingMemory::PAGEABLE}});

  bind_basic_enum<CodecExecutionKind>(
      m,
      "CodecExecutionKind",
      {{"SINGLE_BUFFER", CodecExecutionKind::SINGLE_BUFFER},
       {"BATCHED", CodecExecutionKind::BATCHED}});

  bind_basic_enum<TensorPrecision>(
      m,
      "TensorPrecision",
      {{"FP32", TensorPrecision::FP32},
       {"FP16", TensorPrecision::FP16},
       {"BF16", TensorPrecision::BF16},
       {"FP8_E5M2", TensorPrecision::FP8_E5M2},
       {"FP8_E4M3FN", TensorPrecision::FP8_E4M3FN}});

  bind_basic_enum<StoredPartKind>(
      m,
      "StoredPartKind",
      {{"RAW", StoredPartKind::RAW},
       {"COMPRESSED", StoredPartKind::COMPRESSED}});
}

} // namespace bftc::python
