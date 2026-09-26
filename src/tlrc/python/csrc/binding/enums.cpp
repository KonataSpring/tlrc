#include "bindings.h"
#include "nvcomp_codec/common/option_domains.h"
#include "top/option_domains.h"

#include <pybind11/stl.h>

namespace tlrc::python {

template <typename Enum, std::size_t N>
void bind_domain(py::module_& m, const char* name,
                 const std::pair<const char*, Enum> (&domain)[N]) {
  auto e = py::enum_<Enum>(m, name);
  for (const auto& entry : domain) e.value(entry.first, entry.second);
  e.export_values();
}

void bind_enums(py::module_& m) {
  bind_domain(m, "BitcompAlgorithm", nvcomp_codec::kBitcompAlgorithms);
  bind_domain(m, "DeflateAlgorithm", nvcomp_codec::kDeflateAlgorithms);
  bind_domain(m, "CompressionMode", top::kCompressionModes);
  bind_domain(m, "CodecAlgorithm", nvcomp_codec::kCodecAlgorithms);

  bind_domain(m, "DataType", nvcomp_codec::kDataTypes);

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

  bind_domain(m, "ANSCompressionType", nvcomp_codec::kAnsSchemes);

  bind_domain(m, "BatchedCodecBackend", nvcomp_codec::kCodecBackends);

  bind_basic_enum<VerifyStatus>(
      m,
      "VerifyStatus",
      {{"NOT_RUN", VerifyStatus::NOT_RUN},
       {"PASSED", VerifyStatus::PASSED},
       {"FAILED", VerifyStatus::FAILED}});

  bind_domain(m, "ExecutionMode", top::kExecutionModes);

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
       {"FP8_E4M3FN", TensorPrecision::FP8_E4M3FN},
       {"INT8", TensorPrecision::INT8}});

  bind_basic_enum<StoredPartKind>(
      m,
      "StoredPartKind",
      {{"RAW", StoredPartKind::RAW},
       {"COMPRESSED", StoredPartKind::COMPRESSED}});
}

} // namespace tlrc::python
