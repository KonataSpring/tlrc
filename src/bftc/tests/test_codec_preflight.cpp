#include "bftc/bftc.h"
#include "common/memory.h"
#include "nvcomp_codec/common/option_domains.h"
#include "nvcomp_codec/low_level/nvcomp_options.h"
#include "nvcomp_codec/low_level/size_queries.h"
#include "top/planner/workspace_queries.h"
#include "nvcomp_codec/common/batched_internal.h"
#include <atomic>
#include <thread>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace bftc;
namespace {
enum class Failure { NONE, PREFLIGHT, PREFLIGHT_NOT_WRITTEN, QUERY_API, SCRATCH_BOUND, DECODE };
Failure failure = Failure::NONE;
CodecAlgorithm selected_algorithm = CodecAlgorithm::ANS;
std::size_t preflights = 0, decodes = 0;
const nvcompStatus_t rejected = nvcompErrorCannotDecompress;
bool hold_preflight = false;
std::atomic<bool> release_preflight{false};
void CUDART_CB hold_status_download(void*) {
  while (!release_preflight.load(std::memory_order_acquire)) std::this_thread::yield();
}

void before_preflight(CodecAlgorithm algorithm, nvcompStatus_t* statuses,
                       std::size_t count, cudaStream_t stream) {
  if (algorithm != selected_algorithm) throw std::runtime_error("wrong codec preflight dispatch");
  ++preflights;
  std::vector<nvcompStatus_t> initial(count, nvcompSuccess);
  common::check_cuda(cudaMemcpyAsync(initial.data(), statuses, count * sizeof(*statuses),
                                     cudaMemcpyDeviceToHost, stream), "read preflight failure defaults");
  common::check_cuda(cudaStreamSynchronize(stream), "verify preflight failure defaults");
  for (auto value : initial)
    if (value != rejected) throw std::runtime_error("preflight must start fail-closed");
}
void reject_last(nvcompStatus_t* statuses, std::size_t count, cudaStream_t stream) {
  common::check_cuda(cudaMemcpyAsync(statuses + count - 1, &rejected, sizeof(rejected),
                                     cudaMemcpyHostToDevice, stream), "inject last-part rejection");
}
}

#define WRAP_CODEC(Kind, Name) \
extern "C" nvcompStatus_t __real_nvcompBatched##Name##DecompressGetTempSizeSync( \
    const void* const*, const std::size_t*, std::size_t, std::size_t, \
    std::size_t*, std::size_t, nvcompBatched##Name##DecompressOpts_t, nvcompStatus_t*, cudaStream_t); \
extern "C" nvcompStatus_t __wrap_nvcompBatched##Name##DecompressGetTempSizeSync( \
    const void* const* input, const std::size_t* sizes, std::size_t count, std::size_t maximum, \
    std::size_t* scratch, std::size_t total, nvcompBatched##Name##DecompressOpts_t options, \
    nvcompStatus_t* statuses, cudaStream_t stream) { \
  before_preflight(CodecAlgorithm::Kind, statuses, count, stream); \
  if (failure == Failure::QUERY_API) return nvcompErrorNotSupported; \
  if (failure == Failure::PREFLIGHT_NOT_WRITTEN) { *scratch = 0; return nvcompSuccess; } \
  common::check_cuda(cudaMemsetAsync(statuses, 0x55, count * sizeof(*statuses), stream), "poison vendor output"); \
  const auto result = __real_nvcompBatched##Name##DecompressGetTempSizeSync( \
      input, sizes, count, maximum, scratch, total, options, statuses, stream); \
  if (result == nvcompSuccess && failure == Failure::PREFLIGHT) reject_last(statuses, count, stream); \
  if (result == nvcompSuccess && failure == Failure::SCRATCH_BOUND) *scratch = std::numeric_limits<std::size_t>::max(); \
  if (result == nvcompSuccess && hold_preflight) \
    common::check_cuda(cudaLaunchHostFunc(stream, hold_status_download, nullptr), "hold preflight readback"); \
  return result; \
} \
extern "C" nvcompStatus_t __real_nvcompBatched##Name##DecompressAsync( \
    const void* const*, const std::size_t*, const std::size_t*, std::size_t*, std::size_t, \
    void*, std::size_t, void* const*, nvcompBatched##Name##DecompressOpts_t, nvcompStatus_t*, cudaStream_t); \
extern "C" nvcompStatus_t __wrap_nvcompBatched##Name##DecompressAsync( \
    const void* const* input, const std::size_t* sizes, const std::size_t* capacity, \
    std::size_t* actual, std::size_t count, void* scratch, std::size_t scratch_bytes, \
    void* const* output, nvcompBatched##Name##DecompressOpts_t options, nvcompStatus_t* statuses, cudaStream_t stream) { \
  if (selected_algorithm != CodecAlgorithm::Kind) throw std::runtime_error("wrong codec decode dispatch"); \
  ++decodes; \
  const auto result = __real_nvcompBatched##Name##DecompressAsync( \
      input, sizes, capacity, actual, count, scratch, scratch_bytes, output, options, statuses, stream); \
  if (result == nvcompSuccess && failure == Failure::DECODE) reject_last(statuses, count, stream); \
  return result; \
}
WRAP_CODEC(ANS, ANS)
WRAP_CODEC(BITCOMP, Bitcomp)
WRAP_CODEC(CASCADED, Cascaded)
WRAP_CODEC(DEFLATE, Deflate)
WRAP_CODEC(GDEFLATE, Gdeflate)
WRAP_CODEC(LZ4, LZ4)
WRAP_CODEC(SNAPPY, Snappy)
WRAP_CODEC(ZSTD, Zstd)
#undef WRAP_CODEC

void exercise_progress(CodecAlgorithm algorithm) {
  namespace nc = nvcomp_codec;
  selected_algorithm = algorithm;
  failure = Failure::NONE;
  common::StreamHandle stream(nullptr, false);
  common::DeviceBufferOwner input(257), output(257);
  std::vector<std::uint8_t> expected(257, 0x37), actual(257);
  common::check_cuda(cudaMemcpy(input.ptr, expected.data(), expected.size(), cudaMemcpyHostToDevice), "progress input");
  CodecOptions options;
  options.algorithm = algorithm;
  auto encoded = compress_device_buffer(static_cast<const std::uint8_t*>(input.ptr), 257, options, stream.stream);
  nc::BatchedCompressedBuffer borrowed;
  borrowed.device_chunks = {encoded.compressed.d_buffer};
  borrowed.compressed_bytes = {encoded.compressed.compressed_bytes};
  borrowed.low_level_subchunk_compressed_sizes = {encoded.compressed.low_level_subchunk_compressed_sizes};
  nc::BatchedCodecOptions batch_options;
  batch_options.codec_opts = options;
  nc::PendingBatchedDecompression pending;
  preflights = decodes = 0;
  release_preflight.store(false);
  hold_preflight = true;
  try {
    pending = nc::launch_decompress_device_buffers_batched(
        borrowed, {{static_cast<std::uint8_t*>(output.ptr), 257}}, {257}, batch_options, stream.stream);
    if (nc::progress_decompress_device_buffers_batched(pending, stream.stream) || decodes != 0)
      throw std::runtime_error("progress must not wait for or bypass pending preflight");
    release_preflight.store(true, std::memory_order_release);
    common::check_cuda(cudaStreamSynchronize(stream.stream), "complete held preflight");
    if (nc::progress_decompress_device_buffers_batched(pending, stream.stream) || decodes != 1)
      throw std::runtime_error("preflight readiness must only submit one decoder");
    common::check_cuda(cudaStreamSynchronize(stream.stream), "complete progressed decoder");
    if (!nc::progress_decompress_device_buffers_batched(pending, stream.stream) ||
        !nc::progress_decompress_device_buffers_batched(pending, stream.stream) || decodes != 1)
      throw std::runtime_error("decode completion must be checked and idempotent");
    nc::finalize_decompress_device_buffers_batched(pending, stream.stream, true);
    common::check_cuda(cudaMemcpy(actual.data(), output.ptr, 257, cudaMemcpyDeviceToHost), "progress output");
    if (actual != expected) throw std::runtime_error("progressed output differs");
  } catch (...) {
    release_preflight.store(true, std::memory_order_release);
    hold_preflight = false;
    pending = {};
    free_codec_result(encoded);
    throw;
  }
  hold_preflight = false;
  free_codec_result(encoded);
}

void exercise(CodecAlgorithm algorithm, CompressionMode mode) {
  selected_algorithm = algorithm;
  common::StreamHandle stream(nullptr, false);
  const bool direct = mode == CompressionMode::DIRECT;
  const auto precision = direct ? TensorPrecision::FP8_E4M3FN : TensorPrecision::FP32;
  const auto count = direct ? 1u : 33u;
  const auto bytes = direct ? 1u : count * 4;
  common::DeviceBufferOwner input(bytes), output(bytes);
  std::vector<std::uint8_t> expected(bytes), actual(bytes);
  for (std::size_t i = 0; i < bytes; ++i) expected[i] = static_cast<std::uint8_t>(i * 37 + 0xff);
  common::check_cuda(cudaMemcpy(input.ptr, expected.data(), bytes, cudaMemcpyHostToDevice), "input bits");
  CompressTensorViewsRequest encode;
  encode.compression_mode = mode;
  encode.codec_opts.algorithm = algorithm;
  encode.scheduler_opts.external_stream = stream.stream;
  encode.scheduler_opts.workspace_reuse = 1;
  encode.tensors.push_back({input.ptr, bytes, precision, make_contiguous_layout(count), "tensor", "", 0});
  auto compressed = tensors_split_compress(encode);
  CompressionPackageOwner package(std::move(compressed.package));
  auto query_options = package.get().meta.codec_opts;
  query_options.data_type = package.get().meta.tensors.front().exp_codec_data_type;
  for (std::size_t chunks : {std::size_t(1), std::size_t(3)}) {
    namespace ll = nvcomp_codec::low_level;
    std::size_t compression = 0, decompression = 0;
    const auto compress_status = ll::query_compress_temp_status(query_options, chunks, 65536, chunks * 65536, &compression);
    const auto decompress_status = ll::query_decompress_temp_status(query_options, chunks, 65536, chunks * 65536, &decompression);
    if (compress_status != nvcompSuccess || decompress_status != nvcompSuccess ||
        compression != top::planner::query_planner_compress_temp_bytes(query_options, chunks, 65536, chunks * 65536) ||
        decompression != top::planner::query_planner_decompress_temp_bytes(query_options, chunks, 65536, chunks * 65536) ||
        compression != ll::low_level_compress_temp_bytes(query_options, chunks, 65536, chunks * 65536) ||
        decompression != ll::low_level_decompress_temp_bytes(query_options, chunks, 65536, chunks * 65536))
      throw std::runtime_error("planner/runtime workspace queries diverged");
  }
  DecompressIntoTensorViewsRequest decode;
  decode.package = package.get();
  decode.scheduler_opts.external_stream = stream.stream;
  decode.scheduler_opts.workspace_reuse = 1;
  decode.outputs.push_back({output.ptr, bytes, precision, make_contiguous_layout(count), "tensor", "", 0});
  for (auto selected : {Failure::NONE, Failure::PREFLIGHT, Failure::PREFLIGHT_NOT_WRITTEN,
                       Failure::QUERY_API, Failure::SCRATCH_BOUND, Failure::DECODE, Failure::NONE}) {
    failure = selected;
    preflights = decodes = 0;
    bool failed = false;
    try { tensors_decompress_merge(decode); }
    catch (const std::runtime_error& error) {
      const auto message = std::string(error.what());
      const auto expected_error = selected == Failure::QUERY_API ? "nvCOMP status 11" :
          selected == Failure::SCRATCH_BOUND ? "exceeds the planned upper bound" : "nvCOMP status 12";
      failed = message.find(expected_error) != std::string::npos;
      if (!failed) throw;
    }
    const bool preflight_failed = selected != Failure::NONE && selected != Failure::DECODE;
    if (failed != (selected != Failure::NONE) || preflights != 1 ||
        decodes != (preflight_failed ? 0u : 1u))
      throw std::runtime_error("preflight/decode stage checks were bypassed");
    if (!failed) {
      common::check_cuda(cudaMemcpy(actual.data(), output.ptr, bytes, cudaMemcpyDeviceToHost), "restored bits");
      if (actual != expected) throw std::runtime_error("codec round-trip differs");
    }
  }
  std::cout << codec_algorithm_to_string(algorithm) << ": " << (direct ? "DIRECT" : "BOTH")
            << " dispatch, failure stages and recovery passed\n";
}
int main() {
  try {
    for (const auto& algorithm : nvcomp_codec::kCodecAlgorithms) {
      for (auto mode : {CompressionMode::DIRECT, CompressionMode::BOTH}) exercise(algorithm.second, mode);
      exercise_progress(algorithm.second);
    }
    // Keep a real vendor rejection alongside the cross-codec injected errors.
    selected_algorithm = CodecAlgorithm::ANS;
    failure = Failure::NONE;
    common::StreamHandle stream(nullptr, false);
    common::DeviceBufferOwner input(2), output(2);
    const std::uint8_t bytes[2] = {0x38, 0x40};
    common::check_cuda(cudaMemcpy(input.ptr, bytes, 2, cudaMemcpyHostToDevice), "capacity-test input");
    CodecOptions options;
    options.data_type = DataType::FLOAT8_E4M3;
    auto encoded = compress_device_buffer(static_cast<const std::uint8_t*>(input.ptr), 2, options, stream.stream);
    bool rejected_capacity = false;
    try {
      decompress_device_buffer(encoded.compressed, static_cast<std::uint8_t*>(output.ptr), 1, options, stream.stream);
    } catch (const std::runtime_error& error) {
      rejected_capacity = std::string(error.what()).find("nvCOMP status 15") != std::string::npos;
    } catch (...) { free_codec_result(encoded); throw; }
    free_codec_result(encoded);
    if (!rejected_capacity) throw std::runtime_error("vendor capacity rejection was lost");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
