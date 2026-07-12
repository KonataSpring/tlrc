#include "nvcomp_codec/high_level/session.h"

#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_options.h"

#include <string>

#include <nvcomp/ans.hpp>
#include <nvcomp/bitcomp.hpp>
#include <nvcomp/cascaded.hpp>
#include <nvcomp/deflate.hpp>
#include <nvcomp/gdeflate.hpp>
#include <nvcomp/lz4.hpp>
#include <nvcomp/snappy.hpp>
#include <nvcomp/zstd.hpp>

namespace tensor_cucomp::nvcomp_codec::high_level {
namespace {

nvcomp::ChecksumPolicy to_high_level_checksum_policy(ChecksumPolicy p) {
  switch (p) {
    case ChecksumPolicy::NO_CHECKSUM:
      return nvcomp::ChecksumPolicy::NoComputeNoVerify;
    case ChecksumPolicy::COMPUTE_AND_VERIFY:
      return nvcomp::ChecksumPolicy::ComputeAndVerify;
  }
  return nvcomp::ChecksumPolicy::NoComputeNoVerify;
}

nvcomp::BitstreamKind to_high_level_bitstream_kind(BitstreamKind k) {
  switch (k) {
    case BitstreamKind::RAW:
      return nvcomp::BitstreamKind::RAW;
    case BitstreamKind::NVCOMP_NATIVE:
      return nvcomp::BitstreamKind::NVCOMP_NATIVE;
  }
  return nvcomp::BitstreamKind::NVCOMP_NATIVE;
}

} // namespace

std::shared_ptr<nvcomp::nvcompManagerBase> make_high_level_manager_for_batched_codec(
    const BatchedCodecOptions& opts,
    cudaStream_t stream) {
  const auto checksum = to_high_level_checksum_policy(opts.codec_opts.checksum_mode);
  const auto bitstream = to_high_level_bitstream_kind(opts.codec_opts.bitstream_mode);
  const std::size_t chunk_size = opts.codec_opts.chunk_size;

  switch (opts.codec_opts.algorithm) {
    case CodecAlgorithm::ANS: {
      nvcompBatchedANSCompressOpts_t c = nvcompBatchedANSCompressDefaultOpts;
      nvcompBatchedANSDecompressOpts_t d = nvcompBatchedANSDecompressDefaultOpts;
      c.type = to_nvcomp_ans_type(opts.codec_opts.ans_scheme);
      c.data_type = to_nvcomp_type(opts.codec_opts.data_type);
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      d.backend = to_nvcomp_decompress_backend(opts.codec_opts.decompress_backend);
#endif
      return std::make_shared<nvcomp::ANSManager>(chunk_size, c, d, stream, checksum, bitstream);
    }
    case CodecAlgorithm::BITCOMP: {
      nvcompBatchedBitcompCompressOpts_t c = nvcompBatchedBitcompCompressDefaultOpts;
      nvcompBatchedBitcompDecompressOpts_t d = nvcompBatchedBitcompDecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      d.backend = to_nvcomp_decompress_backend(opts.codec_opts.decompress_backend);
#endif
#ifdef nvcompBatchedBitcompAlgorithmDefault
      c.algorithm = static_cast<nvcompBatchedBitcompAlgorithm_t>(opts.codec_opts.bitcomp_algorithm);
#else
      c.algorithm = opts.codec_opts.bitcomp_algorithm;
#endif
      c.data_type = to_nvcomp_type(opts.codec_opts.data_type);
      return std::make_shared<nvcomp::BitcompManager>(chunk_size, c, d, stream, checksum, bitstream);
    }
    case CodecAlgorithm::LZ4: {
      nvcompBatchedLZ4CompressOpts_t c = nvcompBatchedLZ4CompressDefaultOpts;
      nvcompBatchedLZ4DecompressOpts_t d = nvcompBatchedLZ4DecompressDefaultOpts;
      c.data_type = to_nvcomp_type(opts.codec_opts.data_type);
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      d.backend = to_nvcomp_decompress_backend(opts.codec_opts.decompress_backend);
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_HARDWARE
      d.sort_before_hw_decompress = opts.codec_opts.sort_before_hw_decompress;
#endif
      return std::make_shared<nvcomp::LZ4Manager>(chunk_size, c, d, stream, checksum, bitstream);
    }
    case CodecAlgorithm::SNAPPY: {
      nvcompBatchedSnappyCompressOpts_t c = nvcompBatchedSnappyCompressDefaultOpts;
      nvcompBatchedSnappyDecompressOpts_t d = nvcompBatchedSnappyDecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      d.backend = to_nvcomp_decompress_backend(opts.codec_opts.decompress_backend);
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_HARDWARE
      d.sort_before_hw_decompress = opts.codec_opts.sort_before_hw_decompress;
#endif
      return std::make_shared<nvcomp::SnappyManager>(chunk_size, c, d, stream, checksum, bitstream);
    }
    case CodecAlgorithm::DEFLATE: {
      nvcompBatchedDeflateCompressOpts_t c = nvcompBatchedDeflateCompressDefaultOpts;
      nvcompBatchedDeflateDecompressOpts_t d = nvcompBatchedDeflateDecompressDefaultOpts;
#ifdef nvcompBatchedDeflateAlgorithmDefault
      c.algorithm = static_cast<nvcompBatchedDeflateAlgorithm_t>(opts.codec_opts.deflate_algorithm);
#else
      c.algorithm = opts.codec_opts.deflate_algorithm;
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      d.backend = to_nvcomp_decompress_backend(opts.codec_opts.decompress_backend);
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_HARDWARE
      d.sort_before_hw_decompress = opts.codec_opts.sort_before_hw_decompress;
#endif
      return std::make_shared<nvcomp::DeflateManager>(chunk_size, c, d, stream, checksum, bitstream);
    }
    case CodecAlgorithm::GDEFLATE: {
      nvcompBatchedGdeflateCompressOpts_t c = nvcompBatchedGdeflateCompressDefaultOpts;
      nvcompBatchedGdeflateDecompressOpts_t d = nvcompBatchedGdeflateDecompressDefaultOpts;
#ifdef nvcompBatchedGdeflateAlgorithmDefault
      c.algorithm = static_cast<nvcompBatchedGdeflateAlgorithm_t>(opts.codec_opts.gdeflate_algorithm);
#else
      c.algorithm = opts.codec_opts.gdeflate_algorithm;
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      d.backend = to_nvcomp_decompress_backend(opts.codec_opts.decompress_backend);
#endif
      return std::make_shared<nvcomp::GdeflateManager>(chunk_size, c, d, stream, checksum, bitstream);
    }
    case CodecAlgorithm::ZSTD: {
      nvcompBatchedZstdCompressOpts_t c = nvcompBatchedZstdCompressDefaultOpts;
      nvcompBatchedZstdDecompressOpts_t d = nvcompBatchedZstdDecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      d.backend = to_nvcomp_decompress_backend(opts.codec_opts.decompress_backend);
#endif
      return std::make_shared<nvcomp::ZstdManager>(chunk_size, c, d, stream, checksum, bitstream);
    }
    case CodecAlgorithm::CASCADED: {
      nvcompBatchedCascadedCompressOpts_t c = nvcompBatchedCascadedCompressDefaultOpts;
      nvcompBatchedCascadedDecompressOpts_t d = nvcompBatchedCascadedDecompressDefaultOpts;
      if (opts.codec_opts.cascaded_internal_chunk_bytes != 0) c.internal_chunk_bytes = opts.codec_opts.cascaded_internal_chunk_bytes;
      c.type = to_nvcomp_type(opts.codec_opts.data_type);
      c.num_RLEs = opts.codec_opts.cascaded_rles;
      c.num_deltas = opts.codec_opts.cascaded_deltas;
      c.use_bp = opts.codec_opts.cascaded_use_bp;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      d.backend = to_nvcomp_decompress_backend(opts.codec_opts.decompress_backend);
#endif
      return std::make_shared<nvcomp::CascadedManager>(chunk_size, c, d, stream, checksum, bitstream);
    }
    default:
      throw_invalid("unsupported algorithm for HIGH_LEVEL manager batched compression");
  }
}

bool high_level_manager_session_needed(const BatchedCodecOptions& opts) {
  return resolve_batched_codec_backend_checked(opts) ==
             BatchedCodecBackend::HIGH_LEVEL &&
         high_level_batched_bitstream_supported(opts);
}

void check_high_level_compress_statuses(const std::vector<nvcomp::CompressionConfig>& configs) {
  for (std::size_t i = 0; i < configs.size(); ++i) {
    const nvcompStatus_t* st = configs[i].get_status();
    if (st != nullptr && *st != nvcompSuccess) {
      throw_runtime("HIGH_LEVEL batched compression reported nvcomp error on element " + std::to_string(i));
    }
  }
}

void check_high_level_decompress_statuses(const std::vector<nvcomp::DecompressionConfig>& configs) {
  for (std::size_t i = 0; i < configs.size(); ++i) {
    const nvcompStatus_t* st = configs[i].get_status();
    if (st != nullptr && *st != nvcompSuccess) {
      throw_runtime("HIGH_LEVEL batched decompression reported nvcomp error on element " + std::to_string(i));
    }
  }
}

HighLevelManagerSession::HighLevelManagerSession(
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    int device) {
  if (!high_level_manager_session_needed(opts)) {
    return;
  }
  stream_ = stream;
  device_ = device;
  reuse_staging_ = (opts.workspace_reuse != 0);
  manager_ = make_high_level_manager_for_batched_codec(opts, stream);
  if (opts.collect_scratch_metrics != 0) {
    scratch_tracker_ = std::make_shared<HighLevelScratchTracker>(stream);
    install_high_level_scratch_tracker(*manager_, scratch_tracker_);
  }
}

HighLevelManagerSession::~HighLevelManagerSession() noexcept {
  common::ScopedDeviceNoThrow scoped_device(device_);
  if (!scoped_device.ready()) {
    return;
  }
  if (stream_work_in_flight_ || batch_compaction_workspace_.in_flight) {
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
      cudaGetLastError();
    }
    batch_compaction_workspace_.in_flight = false;
    stream_work_in_flight_ = false;
  }
  if (manager_ != nullptr) {
    try {
      manager_->deallocate_gpu_mem();
    } catch (...) {
      cudaGetLastError();
    }
    manager_.reset();
  }
}

void HighLevelManagerSession::begin_staging() {
  if (!reuse_staging_) {
    return;
  }
  if (staging_active_) {
    throw_runtime(
        "internal error: overlapping HIGH_LEVEL session staging reuse on one stream");
  }
  staging_active_ = true;
  host_input_ptrs_.clear();
  host_output_ptrs_.clear();
}

void HighLevelManagerSession::end_staging() noexcept {
  staging_active_ = false;
  host_input_ptrs_.clear();
  host_output_ptrs_.clear();
}

PinnedSizeBuffer& HighLevelManagerSession::ensure_pinned_size_buffer(std::size_t count) {
  if (h_comp_sizes_.count < count) {
    h_comp_sizes_ = PinnedSizeBuffer(count);
  }
  return h_comp_sizes_;
}

CodecDeviceBufferOwner& HighLevelManagerSession::ensure_device_size_buffer(std::size_t bytes) {
  if (d_comp_sizes_.buf.bytes < bytes) {
    d_comp_sizes_ = CodecDeviceBufferOwner(bytes, stream_, true);
  }
  return d_comp_sizes_;
}

common::DeviceBufferOwner& HighLevelManagerSession::ensure_bound_output_arena(
    std::size_t bytes) {
  if (!reuse_staging_) {
    throw_runtime(
        "internal error: HIGH_LEVEL bound arena reuse requires workspace_reuse");
  }
  if (bound_output_arena_.bytes < bytes) {
    bound_output_arena_ =
        common::DeviceBufferOwner(bytes, device_, stream_, true);
  }
  return bound_output_arena_;
}

} // namespace tensor_cucomp::nvcomp_codec::high_level
