#include "nvcomp_codec/common/codec_validation.h"
#include "common/common_internal.h"
#include "nvcomp_codec/common/option_domains.h"
#include <string_view>
namespace tlrc::nvcomp_codec {
DecompressBackend parse_decompress_backend(const std::string& value) {
  static constexpr std::pair<std::string_view, DecompressBackend> aliases[] = {
      {"", DecompressBackend::DEFAULT}, {"default", DecompressBackend::DEFAULT},
      {"cuda", DecompressBackend::CUDA}, {"gpu", DecompressBackend::CUDA},
      {"hardware", DecompressBackend::HARDWARE}, {"hw", DecompressBackend::HARDWARE},
      {"de", DecompressBackend::HARDWARE}};
  const auto normalized = common::lower_ascii(value);
  for (const auto& entry : aliases) {
    if (entry.first == normalized) return entry.second;
  }
  common::throw_invalid("codec_opts.decompress_backend is unsupported: " + value);
}

void validate_codec_backend(BatchedCodecBackend backend) {
  common::require_enum(kCodecBackends, backend, "codec backend");
}

void validate_cascaded_internal_chunk_bytes(int bytes) {
  // nvCOMP 5.3 ignores this vendor field and always uses 4096 internally.
  if (bytes != 4096)
    common::throw_invalid("cascaded_internal_chunk_bytes must be 4096; nvCOMP 5.3 does not support tuning it");
}

std::size_t codec_element_bytes(DataType type) {
  switch (type) {
    case DataType::CHAR:
    case DataType::UCHAR:
    case DataType::FLOAT8_E4M3: return 1;
    case DataType::SHORT:
    case DataType::USHORT:
    case DataType::FLOAT16: return 2;
    case DataType::INT:
    case DataType::UINT: return 4;
    case DataType::LONGLONG:
    case DataType::ULONGLONG: return 8;
  }
  common::throw_invalid("codec data_type is invalid");
}

void validate_low_level_features(const CodecOptions& opts) {
  switch (opts.checksum_mode) {
    case ChecksumPolicy::NO_CHECKSUM:
      break;
    default:
      common::throw_invalid("nvCOMP LOW_LEVEL supports only checksum_mode=NO_CHECKSUM");
  }
  switch (opts.bitstream_mode) {
    case BitstreamKind::NVCOMP_NATIVE:
      break;
    default:
      common::throw_invalid("nvCOMP LOW_LEVEL requires bitstream_mode=NVCOMP_NATIVE");
  }
}

void validate_codec_options(const CodecOptions& opts) {
  common::require_enum(kCodecAlgorithms, opts.algorithm, "codec_opts.algorithm");
  common::require_enum(kDataTypes, opts.data_type, "codec_opts.data_type");
  common::require_enum(kAnsSchemes, opts.ans_scheme, "codec_opts.ans_scheme");
  common::require_enum(kBitcompAlgorithms, opts.bitcomp_algorithm, "codec_opts.bitcomp_algorithm");
  common::require_enum(kDeflateAlgorithms, opts.deflate_algorithm, "codec_opts.deflate_algorithm");
  common::require_enum(kDeflateAlgorithms, opts.gdeflate_algorithm, "codec_opts.gdeflate_algorithm");
  validate_low_level_features(opts);
  if (opts.algorithm == CodecAlgorithm::CASCADED)
    validate_cascaded_internal_chunk_bytes(opts.cascaded_internal_chunk_bytes);
  if (opts.chunk_size == 0) {
    common::throw_invalid("codec_opts.chunk_size must be > 0");
  }
  if (opts.cascaded_internal_chunk_bytes <= 0) {
    common::throw_invalid("codec_opts.cascaded_internal_chunk_bytes must be > 0");
  }
  if (opts.cascaded_rles < 0) {
    common::throw_invalid("codec_opts.cascaded_rles must be >= 0");
  }
  if (opts.cascaded_deltas < 0) {
    common::throw_invalid("codec_opts.cascaded_deltas must be >= 0");
  }
  if (opts.cascaded_use_bp != 0 && opts.cascaded_use_bp != 1) {
    common::throw_invalid("codec_opts.cascaded_use_bp must be 0 or 1");
  }
  if (opts.sort_before_hw_decompress != 0 && opts.sort_before_hw_decompress != 1) {
    common::throw_invalid("codec_opts.sort_before_hw_decompress must be 0 or 1");
  }
  (void)parse_decompress_backend(opts.decompress_backend);
}

}  // namespace tlrc::nvcomp_codec
