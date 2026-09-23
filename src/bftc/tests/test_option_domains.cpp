#include "nvcomp_codec/common/codec_validation.h"
#include "nvcomp_codec/common/option_domains.h"
#include "nvcomp_codec/low_level/nvcomp_options.h"
#include "top/option_domains.h"
#include "top/request_validation.h"
#include "top/planner/execution_plan.h"
#include "top/planner/workspace_queries.h"
#include "nvcomp_codec/low_level/capabilities.h"
#include "nvcomp_codec/common/diagnostics.h"

#include <iostream>
#include <stdexcept>

using namespace bftc;
namespace codec = bftc::nvcomp_codec;

namespace {
void require(bool ok) {
  if (!ok) throw std::runtime_error("option-domain assertion failed");
}
template <typename F>
void rejects(F&& function) {
  try { function(); }
  catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("invalid option was accepted");
}
}  // namespace

int main() {
  // Capability limits are vendor constants, not performance defaults. No large
  // buffers are allocated to exercise boundary values.
  const auto deflate = codec::codec_chunk_limits(CodecAlgorithm::DEFLATE);
  require(deflate.compression_input == nvcompDeflateCompressionMaxAllowedChunkSize);
  const auto gdeflate = codec::codec_chunk_limits(CodecAlgorithm::GDEFLATE);
  require(gdeflate.compression_input == nvcompGdeflateCompressionMaxAllowedChunkSize);
  const auto zstd = codec::codec_chunk_limits(CodecAlgorithm::ZSTD);
  require(zstd.compression_input == nvcompZstdCompressionMaxAllowedChunkSize);
  CodecOptions limits;
  limits.algorithm = CodecAlgorithm::DEFLATE;
  limits.chunk_size = deflate.compression_input;
  codec::validate_codec_chunk_size(limits, codec::CodecOperation::COMPRESS);
  ++limits.chunk_size;
  rejects([&] { codec::validate_codec_chunk_size(limits, codec::CodecOperation::COMPRESS); });
  codec::validate_codec_chunk_size(limits, codec::CodecOperation::DECOMPRESS);
  codec::validate_codec_decompression_sizes(deflate.decompression_input,
      deflate.decompression_output, deflate);
  rejects([&] { codec::validate_codec_decompression_sizes(deflate.decompression_input + 1,
      1, deflate); });
  rejects([&] { codec::validate_codec_decompression_sizes(1,
      deflate.decompression_output + 1, deflate); });
  alignas(256) char aligned[256]{};
  codec::validate_codec_buffer_alignment(aligned, sizeof(aligned), 8, "test input");
  rejects([&] { codec::validate_codec_buffer_alignment(aligned + 1, 1, 8, "test input"); });
  rejects([&] { codec::validate_codec_buffer_alignment(aligned, 1, 0, "test temp"); });
  CodecRuntimeInfo info;
  codec::populate_runtime_properties(info);
  require(info.nvcomp_version == 5300 && info.nvcomp_cudart_version >= 13000);
  require(codec::nvcomp_status_message(nvcompErrorAlignment).find("17") != std::string::npos);
  require(codec::nvcomp_status_message(nvcompErrorAlignment).find("alignment") != std::string::npos);
  CodecOptions cascaded;
  cascaded.algorithm = CodecAlgorithm::CASCADED;
  cascaded.cascaded_internal_chunk_bytes = 8192;
  rejects([&] { codec::validate_codec_options(cascaded); });
  rejects([&] { codec::low_level::make_low_level_cascaded_compress_opts(cascaded); });
  for (const auto& entry : codec::kCodecAlgorithms)
    require(codec_algorithm_from_string(codec_algorithm_to_string(entry.second)) == entry.second);
  for (const auto& entry : codec::kCodecAlgorithms) {
    CodecOptions opts;
    opts.algorithm = entry.second;
    for (auto operation : {codec::CodecOperation::COMPRESS, codec::CodecOperation::DECOMPRESS}) {
      const auto a = codec::codec_alignments(opts, operation);
      require(a.input && a.output && a.temp);
      require(8 % (operation == codec::CodecOperation::COMPRESS ? a.output : a.input) == 0);
    }
  }
  for (const auto& entry : codec::kDataTypes) {
    require(data_type_from_string(data_type_to_string(entry.second)) == entry.second);
    require(codec::codec_element_bytes(entry.second) != 0);
    (void)codec::to_nvcomp_type(entry.second);
  }
  require(codec::codec_element_bytes(DataType::UINT) == 4);
  require(codec::codec_element_bytes(DataType::FLOAT16) == 2);
  require(codec::codec_element_bytes(DataType::ULONGLONG) == 8);
  rejects([] { codec::codec_element_bytes(static_cast<DataType>(99)); });
  rejects([] { codec::to_nvcomp_ans_type(static_cast<ANSCompressionType>(99)); });
  for (const char* alias : {"", "default", "DEFAULT", "cuda", "GPU", "hardware", "hw", "de"}) {
    CodecOptions opts;
    opts.decompress_backend = alias;
    codec::validate_codec_options(opts);
    (void)codec::to_nvcomp_decompress_backend(alias);
    require(opts.decompress_backend == alias);
  }
  for (const char* invalid : {"cpu", "hybrid", "unknown"}) {
    CodecOptions opts;
    opts.decompress_backend = invalid;
    rejects([&] { codec::validate_codec_options(opts); });
    rejects([&] { codec::to_nvcomp_decompress_backend(invalid); });
    // Query-time option construction must reject exactly what execution rejects,
    // rather than silently querying the vendor's default backend.
    for (const auto& entry : codec::kCodecAlgorithms) {
      opts.algorithm = entry.second;
      std::size_t scratch = 0;
      rejects([&] { top::planner::query_planner_decompress_temp_status(
          opts, 1, 65536, 65536, &scratch); });
    }
  }
  for (const auto& entry : codec::kBitcompAlgorithms) {
    CodecOptions opts;
    opts.bitcomp_algorithm = entry.second;
    codec::validate_codec_options(opts);
    require(codec::low_level::make_low_level_bitcomp_compress_opts(opts).algorithm ==
            static_cast<int>(entry.second));
  }
  for (const auto& entry : codec::kDeflateAlgorithms) {
    CodecOptions opts;
    opts.deflate_algorithm = opts.gdeflate_algorithm = entry.second;
    codec::validate_codec_options(opts);
    require(codec::low_level::make_low_level_deflate_compress_opts(opts).algorithm ==
            static_cast<int>(entry.second));
    require(codec::low_level::make_low_level_gdeflate_compress_opts(opts).algorithm ==
            static_cast<int>(entry.second));
  }
  CodecOptions bad;
  bad.bitcomp_algorithm = static_cast<BitcompAlgorithm>(2);
  rejects([&] { codec::validate_codec_options(bad); });
  rejects([&] { codec::low_level::make_low_level_bitcomp_compress_opts(bad); });
  bad = {};
  bad.deflate_algorithm = static_cast<DeflateAlgorithm>(6);
  rejects([&] { codec::validate_codec_options(bad); });
  rejects([&] { codec::low_level::make_low_level_deflate_compress_opts(bad); });
  SchedulerOptions scheduler;
  for (auto window : top::kInputStagingWindowBytes) {
    scheduler.input_staging_window_bytes = window;
    top::validate_scheduler_options(scheduler);
  }
  scheduler.input_staging_window_bytes = 96ull << 20;
  rejects([&] { top::validate_scheduler_options(scheduler); });
  scheduler = {};
  scheduler.execution_mode = static_cast<ExecutionMode>(1);
  rejects([&] { top::validate_scheduler_options(scheduler); });
  rejects([] { codec::validate_codec_backend(static_cast<BatchedCodecBackend>(0)); });
  rejects([] { top::planner::make_execution_plan({}, {}, nullptr,
      static_cast<top::planner::BatchMemoryOperation>(99), false); });
  std::cout << "option domains passed (CPU-only; no CUDA context required)\n";
}
