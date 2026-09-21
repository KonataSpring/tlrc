#include "nvcomp_codec/common/codec_validation.h"
#include "common/common_internal.h"
namespace bftc::nvcomp_codec {
void validate_codec_options(const CodecOptions& opts) {
  switch (opts.algorithm) {
    case CodecAlgorithm::ANS:
    case CodecAlgorithm::BITCOMP:
    case CodecAlgorithm::CASCADED:
    case CodecAlgorithm::GDEFLATE:
    case CodecAlgorithm::DEFLATE:
    case CodecAlgorithm::LZ4:
    case CodecAlgorithm::SNAPPY:
    case CodecAlgorithm::ZSTD:
      break;
    default:
      common::throw_invalid("codec_opts.algorithm is invalid");
  }
  switch (opts.data_type) {
    case DataType::CHAR:
    case DataType::UCHAR:
    case DataType::SHORT:
    case DataType::USHORT:
    case DataType::INT:
    case DataType::UINT:
    case DataType::LONGLONG:
    case DataType::ULONGLONG:
    case DataType::FLOAT16:
    case DataType::FLOAT8_E4M3:
      break;
    default:
      common::throw_invalid("codec_opts.data_type is invalid");
  }
  switch (opts.ans_scheme) {
    case ANSCompressionType::AUTO:
    case ANSCompressionType::RANS:
      break;
    default:
      common::throw_invalid("codec_opts.ans_scheme is invalid");
  }
  switch (opts.checksum_mode) {
    case ChecksumPolicy::NO_CHECKSUM:
    case ChecksumPolicy::COMPUTE_AND_VERIFY:
      break;
    default:
      common::throw_invalid("codec_opts.checksum_mode is invalid");
  }
  switch (opts.bitstream_mode) {
    case BitstreamKind::NVCOMP_NATIVE:
    case BitstreamKind::RAW:
      break;
    default:
      common::throw_invalid("codec_opts.bitstream_mode is invalid");
  }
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
  if (opts.bitcomp_algorithm < 0 || opts.bitcomp_algorithm > 1) {
    common::throw_invalid("codec_opts.bitcomp_algorithm must be 0 or 1");
  }
  if (opts.deflate_algorithm < 0 || opts.deflate_algorithm > 5) {
    common::throw_invalid("codec_opts.deflate_algorithm must be in [0, 5]");
  }
  if (opts.gdeflate_algorithm < 0 || opts.gdeflate_algorithm > 5) {
    common::throw_invalid("codec_opts.gdeflate_algorithm must be in [0, 5]");
  }
  const std::string backend = common::lower_ascii(opts.decompress_backend);
  if (!(backend.empty() || backend == "default" || backend == "cuda" || backend == "gpu" ||
        backend == "hardware" || backend == "hw" || backend == "de" ||
        backend == "cpu" || backend == "hybrid")) {
    common::throw_invalid(
        "codec_opts.decompress_backend must be one of: default/cuda/gpu/hardware/hw/de/cpu/hybrid");
  }
}

}
