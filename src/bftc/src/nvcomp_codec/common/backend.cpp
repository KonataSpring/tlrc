#include "bftc/nvcomp_codec.h"
#include "common/common_internal.h"
namespace bftc {
using common::lower_ascii;
using common::throw_runtime;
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
    case DataType::FLOAT8_E4M3: return "float8_e4m3";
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
  if (v == "float8_e4m3") return DataType::FLOAT8_E4M3;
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
    case BatchedCodecBackend::LOW_LEVEL:
      return "LOW_LEVEL";
  }
  throw_runtime("unknown batched codec backend");
}

} // namespace bftc

