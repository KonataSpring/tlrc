#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace tlrc {

enum class CodecAlgorithm {
  ANS,
  BITCOMP,
  CASCADED,
  GDEFLATE,
  DEFLATE,
  LZ4,
  SNAPPY,
  ZSTD
};

enum class DataType {
  CHAR,
  UCHAR,
  SHORT,
  USHORT,
  INT,
  UINT,
  LONGLONG,
  ULONGLONG,
  FLOAT16,
  FLOAT8_E4M3
};

enum class ChecksumPolicy {
  NO_CHECKSUM,
  COMPUTE_AND_VERIFY
};

enum class BitstreamKind {
  NVCOMP_NATIVE,
  RAW
};

enum class ANSCompressionType {
  AUTO,
  RANS
};

enum class BitcompAlgorithm {
  DEFAULT = 0,
  SPARSE = 1
};

// Shared by nvCOMP Deflate and Gdeflate. Values are metadata v6 wire IDs.
enum class DeflateAlgorithm {
  ENTROPY_ONLY = 0,
  LOW_COMPRESSION = 1,
  MEDIUM_COMPRESSION = 2,
  // nvCOMP 5.3 reserves ID 3 and currently executes its medium algorithm.
  RESERVED_MEDIUM = 3,
  HIGH_COMPRESSION = 4,
  MAX_COMPRESSION = 5
};

enum class BatchedCodecBackend {
  // Wire value 0 is reserved; LOW_LEVEL descriptors use ID 1.
  LOW_LEVEL = 1
};

enum class VerifyStatus {
  NOT_RUN = 0,
  PASSED = 1,
  FAILED = 2
};

struct CodecOptions {
  CodecAlgorithm algorithm = CodecAlgorithm::ANS;
  DataType data_type = DataType::CHAR;

  std::size_t chunk_size = 64 * 1024;

  // nvCOMP 5.3 fixes its internal Cascaded chunk at 4096. Other values are
  // rejected for CASCADED; retain the field and its metadata v6 representation.
  int cascaded_internal_chunk_bytes = 4096;
  int cascaded_rles = 4;
  int cascaded_deltas = 2;
  int cascaded_use_bp = 1;

  BitcompAlgorithm bitcomp_algorithm = BitcompAlgorithm::DEFAULT;
  DeflateAlgorithm deflate_algorithm = DeflateAlgorithm::LOW_COMPRESSION;
  DeflateAlgorithm gdeflate_algorithm = DeflateAlgorithm::LOW_COMPRESSION;

  ANSCompressionType ans_scheme = ANSCompressionType::RANS;

  ChecksumPolicy checksum_mode = ChecksumPolicy::NO_CHECKSUM;
  BitstreamKind bitstream_mode = BitstreamKind::NVCOMP_NATIVE;

  // Parsed by the codec-owned whitelist. Preserve original spelling in metadata.
  // "default" / "cuda" / "hardware" (plus documented aliases).
  std::string decompress_backend = "cuda";

  int sort_before_hw_decompress = 0;

};

struct DeviceBuffer {
  void* ptr = nullptr;
  std::size_t bytes = 0;
};

struct CompressedBuffer {
  DeviceBuffer d_buffer;
  std::size_t compressed_bytes = 0;
  std::vector<std::uint32_t> low_level_subchunk_compressed_sizes;
  // Allocation device for safe destruction after the caller switches GPUs.
  int device = -1;
};

struct RunMetrics {
  // Stable library phase timings. These are tlrc phase durations, not
  // pure nvCOMP kernel-only timings.
  double split_ms = 0.0;
  double compress_ms = 0.0;
  double decompress_ms = 0.0;
  double merge_ms = 0.0;
  double validation_ms = 0.0;
  double selection_ms = 0.0;
  double plan_ms = 0.0;
  double host_to_device_stage_ms = 0.0;
  double device_to_device_stage_ms = 0.0;
  double device_to_host_stage_ms = 0.0;
  double output_alloc_ms = 0.0;
  double python_marshal_ms = 0.0;
  double write_ms = 0.0;
  double read_ms = 0.0;
  double package_assembly_ms = 0.0;
  double codec_finalize_sync_ms = 0.0;
  double total_ms = 0.0;

  // Split-domain metrics: logical EXP+SM bytes versus stored payload bytes.
  double compression_ratio = 0.0;
  double compression_throughput_gbs = 0.0;
  double decompression_throughput_gbs = 0.0;

  std::size_t uncompressed_size_bytes = 0;
  std::size_t compressed_size_bytes = 0;

  // Original packed-storage metrics: original packed tensor bytes versus stored payload bytes.
  double compression_ratio_vs_original = 0.0;
  double compression_throughput_gbs_vs_original = 0.0;
  double decompression_throughput_gbs_vs_original = 0.0;

  std::size_t original_storage_bytes = 0;

  VerifyStatus verify_status = VerifyStatus::NOT_RUN;
};

std::string codec_algorithm_to_string(CodecAlgorithm t);
CodecAlgorithm codec_algorithm_from_string(const std::string& s);

std::string data_type_to_string(DataType t);
DataType data_type_from_string(const std::string& s);

std::string checksum_policy_to_string(ChecksumPolicy mode);
ChecksumPolicy checksum_policy_from_string(const std::string& s);

std::string bitstream_kind_to_string(BitstreamKind mode);
BitstreamKind bitstream_kind_from_string(const std::string& s);

std::string ans_scheme_to_string(ANSCompressionType mode);
ANSCompressionType ans_scheme_from_string(const std::string& s);

std::string batched_codec_backend_to_string(BatchedCodecBackend b);

// Returns the owning device allocation and its LOW_LEVEL sidecar. Release with
// free_compressed_buffer(); decoding writes into caller-owned output storage.
CompressedBuffer compress_device_buffer(
    const uint8_t* d_input,
    std::size_t input_bytes,
    const CodecOptions& opts,
    cudaStream_t stream);

// Compressed input must satisfy both the 8-byte packed layout and the codec's
// input alignment. Tensor decode stages misaligned borrowed fields; this
// byte-buffer API rejects such input. RAW input/output rules are independent.
void decompress_device_buffer(
    const CompressedBuffer& compressed,
    uint8_t* d_output,
    std::size_t output_bytes,
    const CodecOptions& opts,
    cudaStream_t stream);

void free_compressed_buffer(CompressedBuffer& buf);

} // namespace tlrc

