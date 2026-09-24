#include "tlrc/nvcomp_codec.h"
#include "common/common_internal.h"
#include "nvcomp_codec/common/option_domains.h"
namespace tlrc {
using common::lower_ascii;
using common::throw_runtime;
namespace {
template <typename Enum, std::size_t N>
std::string domain_name(const std::pair<const char*, Enum> (&domain)[N], Enum value) {
  for (const auto& entry : domain) if (entry.second == value) return entry.first;
  throw_runtime("invalid enum value in codec name conversion");
}

template <typename Enum, std::size_t N>
Enum parse_domain(const std::pair<const char*, Enum> (&domain)[N], const std::string& value) {
  const auto normalized = lower_ascii(value);
  for (const auto& entry : domain) {
    if (lower_ascii(entry.first) == normalized) return entry.second;
  }
  throw_runtime("unsupported codec option string: " + value);
}
}  // namespace
std::string codec_algorithm_to_string(CodecAlgorithm value) {
  return lower_ascii(domain_name(nvcomp_codec::kCodecAlgorithms, value));
}

CodecAlgorithm codec_algorithm_from_string(const std::string& value) {
  return parse_domain(nvcomp_codec::kCodecAlgorithms, value);
}

std::string data_type_to_string(DataType value) {
  return lower_ascii(domain_name(nvcomp_codec::kDataTypes, value));
}

DataType data_type_from_string(const std::string& value) {
  static constexpr std::pair<const char*, DataType> aliases[] = {
      {"int8", DataType::CHAR}, {"uint8", DataType::UCHAR},
      {"int16", DataType::SHORT}, {"uint16", DataType::USHORT},
      {"int32", DataType::INT}, {"uint32", DataType::UINT},
      {"int64", DataType::LONGLONG}, {"uint64", DataType::ULONGLONG},
      {"half", DataType::FLOAT16}};
  const auto normalized = lower_ascii(value);
  for (const auto& entry : aliases) if (normalized == entry.first) return entry.second;
  return parse_domain(nvcomp_codec::kDataTypes, value);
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

std::string ans_scheme_to_string(ANSCompressionType value) {
  return lower_ascii(domain_name(nvcomp_codec::kAnsSchemes, value));
}

ANSCompressionType ans_scheme_from_string(const std::string& value) {
  if (lower_ascii(value) == "default") return ANSCompressionType::AUTO;
  return parse_domain(nvcomp_codec::kAnsSchemes, value);
}

std::string batched_codec_backend_to_string(BatchedCodecBackend value) {
  return domain_name(nvcomp_codec::kCodecBackends, value);
}

} // namespace tlrc

