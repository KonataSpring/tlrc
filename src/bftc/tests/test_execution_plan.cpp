#include "bftc/bftc.h"
#include "common/cuda_utils.h"
#include "nvcomp_codec/high_level/batch_output_compaction.h"
#include "nvcomp_codec/common/batched_cleanup.h"
#include "top/execution/batch_arena.h"
#include "top/package/package.h"
#include "top/planner/execution_plan.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace bftc;
namespace pl = bftc::top::planner;
namespace ex = bftc::top::execution;

namespace {
std::size_t fail_bytes = 0;
int injected = 0;
std::size_t event_waits = 0;
std::size_t stream_waits = 0;
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
void pure_planner_checks() {
  require(pl::assign_group_workers({9, 9, 4, 4}, 2) == std::vector<std::size_t>({0, 1, 0, 1}),
          "deterministic cost assignment");
  pl::ExecutionPlan plan;
  plan.workers = 2;
  plan.budget = 100;
  plan.raw_payload_bytes = 10;
  plan.final_payload_bound = 20;
  plan.assembly_scratch_bytes = 4;
  plan.runs.resize(2);
  for (std::size_t i = 0; i < 2; ++i) {
    pl::BatchMemoryEstimateBreakdown memory;
    memory.variable_bytes = 60;
    memory.non_workspace_variable_bytes = 60;
    memory.retained_output_bytes = 10;
    plan.batches.push_back({i, i, {0, 1, memory}, {i}});
  }
  pl::schedule_execution_rounds(plan, true);
  require(plan.rounds.size() == 2, "global budget must serialize batches");
  require(plan.rounds[0].peak_bytes == 70 && plan.rounds[1].peak_bytes == 80,
          "previous outputs remain resident");
  require(plan.assembly_peak_bytes == 54, "assembly includes retained and final output overlap");
  plan.budget = 20;
  pl::schedule_execution_rounds(plan, true);
  require(plan.rounds.size() == 2 && plan.rounds[0].batches.size() == 1,
          "oversized single group must advance alone");
  // Different codec sessions on the same worker retain separate workspaces.
  plan.budget = 1000;
  plan.workers = 1;
  for (auto& b : plan.batches) {
    b.worker = 0;
    b.range.breakdown.retained_workspace.codec_bytes = 7;
    b.range.breakdown.retained_workspace_bytes = 7;
    b.range.breakdown.non_workspace_variable_bytes = 53;
  }
  pl::schedule_execution_rounds(plan, true);
  require(plan.rounds.back().workspace_after == 14, "session workspace must not be conflated");
  require(plan.assembly_peak_bytes == 68, "assembly keeps all session workspaces");
}

CompressTensorViewsRequest request(void* source, std::size_t count = 2) {
  CompressTensorViewsRequest req;
  req.compression_mode = CompressionMode::BOTH;
  req.scheduler_opts.workspace_reuse = 0;
  req.report_opts.generate_report = 1;
  for (std::size_t i = 0; i < count; ++i) {
    TensorInputView view;
    view.ptr = source;
    view.precision = TensorPrecision::FP32;
    view.layout = make_contiguous_layout(33);
    view.storage_byte_size = 33 * 4;
    view.tensor_index = 7 + 3 * i;
    view.name = "tensor" + std::to_string(i);
    req.tensors.push_back(view);
  }
  return req;
}

void verify(const CompressionPackage& package, const std::vector<std::uint32_t>& expected) {
  DecompressIntoTensorViewsRequest req;
  req.package = package;
  std::vector<std::vector<std::uint32_t>> outputs(package.meta.tensor_count,
                                                  std::vector<std::uint32_t>(33));
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const auto& d = package.meta.tensors[i];
    TensorOutputView v;
    v.ptr = outputs[i].data();
    v.storage_byte_size = outputs[i].size() * 4;
    v.precision = d.precision;
    v.layout = d.layout;
    v.tensor_index = d.tensor_index;
    v.name = d.name;
    req.outputs.push_back(v);
  }
  tensors_decompress_merge(req);
  for (const auto& output : outputs)
    require(output == expected, "bit-exact recovery after failure");
}

void gather_checks() {
  namespace high = bftc::nvcomp_codec::high_level;
  common::DeviceBufferOwner input(32), output(32);
  std::vector<std::uint8_t> bytes(32);
  for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<std::uint8_t>(i + 1);
  common::check_cuda(cudaMemcpy(input.ptr, bytes.data(), bytes.size(), cudaMemcpyHostToDevice),
                     "gather input");
  const auto* source = static_cast<const std::uint8_t*>(input.ptr);
  auto* destination = static_cast<std::uint8_t*>(output.ptr);
  for (bool single : {false, true}) {
    common::check_cuda(cudaMemset(output.ptr, 0xa5, output.bytes), "poison gather output");
    high::HighLevelBatchOutputLayout layout;
    layout.offsets = single ? std::vector<std::size_t>{3} : std::vector<std::size_t>{16, 0};
    layout.bytes = single ? 12 : 23;
    high::HighLevelBatchCompactionWorkspace workspace;
    const std::vector<const std::uint8_t*> sources =
        single ? std::vector<const std::uint8_t*>{source + 1}
               : std::vector<const std::uint8_t*>{source + 1, source + 7};
    const std::vector<std::size_t> sizes =
        single ? std::vector<std::size_t>{5} : std::vector<std::size_t>{3, 5};
    high::compact_high_level_batch_outputs_async(sources, sizes, layout, destination, &workspace,
                                                 nullptr);
    common::check_cuda(cudaStreamSynchronize(nullptr), "gather completion");
    workspace.in_flight = false;
    std::vector<std::uint8_t> got(32), expected(32, 0xa5);
    std::fill(expected.begin(), expected.begin() + layout.bytes, 0);
    for (std::size_t j = 0; j < sizes.size(); ++j) {
      const auto source_offset = static_cast<std::size_t>(sources[j] - source);
      std::copy_n(bytes.begin() + source_offset, sizes[j], expected.begin() + layout.offsets[j]);
    }
    common::check_cuda(cudaMemcpy(got.data(), output.ptr, 32, cudaMemcpyDeviceToHost),
                       "read gather");
    require(got == expected,
            "gather must preserve data, zero only holes, and not write beyond layout");
  }
}

void codec_pack_checks() {
  namespace nc = bftc::nvcomp_codec;
  std::vector<std::uint8_t> expected(112);
  for (std::size_t i = 0; i < expected.size(); ++i)
    expected[i] = static_cast<std::uint8_t>(i * 13 + 7);
  common::DeviceBufferOwner input(expected.size()), output(expected.size());
  common::check_cuda(
      cudaMemcpy(input.ptr, expected.data(), expected.size(), cudaMemcpyHostToDevice),
      "pack source");
  for (int aggregate : {0, 1}) {
    for (bool single : {false, true}) {
      nc::BatchedCodecOptions options;
      options.backend = BatchedCodecBackend::LOW_LEVEL;
      options.codec_opts.algorithm = CodecAlgorithm::SNAPPY;
      options.codec_opts.chunk_size = 32;
      options.aggregate_compressed_outputs = aggregate;
      auto* in = static_cast<std::uint8_t*>(input.ptr);
      auto* out = static_cast<std::uint8_t*>(output.ptr);
      const std::vector<std::size_t> sizes =
          single ? std::vector<std::size_t>{16} : std::vector<std::size_t>{48, 64};
      std::vector<nc::BatchedInputBufferView> inputs;
      std::vector<nc::BatchedOutputBufferView> outputs;
      std::size_t offset = 0;
      for (auto bytes : sizes) {
        inputs.push_back({in + offset, bytes});
        outputs.push_back({out + offset, bytes});
        offset += bytes;
      }
      auto encoded =
          nc::compress_device_buffers_batched_with_oom_retry(inputs, options, nullptr, nullptr);
      nc::BatchedCompressedBufferCleanupGuard cleanup(encoded.compressed, nullptr);
      nc::decompress_device_buffers_batched_with_oom_retry(encoded.compressed, outputs, sizes,
                                                           options, nullptr, nullptr);
      std::vector<std::uint8_t> actual(offset);
      common::check_cuda(cudaMemcpy(actual.data(), out, offset, cudaMemcpyDeviceToHost),
                         "check codec pack");
      require(std::equal(actual.begin(), actual.end(), expected.begin()),
              "aggregate/non-aggregate and single/multiple subchunk packing must round-trip");
    }
  }
}

void gpu_checks() {
  common::ScopedDevice device(0);
  std::vector<std::uint32_t> words(33);
  for (std::size_t i = 0; i < words.size(); ++i) words[i] = 0x7f800001u + i * 1664525u;
  common::DeviceBufferOwner input(words.size() * 4);
  common::check_cuda(cudaMemcpy(input.ptr, words.data(), input.bytes, cudaMemcpyHostToDevice),
                     "input");
  gather_checks();
  codec_pack_checks();
  auto req = request(input.ptr);
  auto tensor_plan = pl::make_tensor_plan(req, false);
  auto meta = top::package::build_representation_meta(req, tensor_plan);
  auto plan = pl::make_execution_plan(meta, req.scheduler_opts, nullptr, true, false);
  require(plan.batches.size() == 1 && plan.batches[0].groups.size() == 2,
          "one complete-group batch");
  require(plan.runs[0].jobs.size() == 4, "BOTH pairs are in the same run");
  const auto halves = pl::bisect_batch(plan, plan.batches[0]);
  require(halves.size() == 2 && halves[0].range.end == 2 && halves[1].range.begin == 2,
          "retry must preserve BOTH pair boundary");
  std::vector<std::size_t> sizes;
  for (const auto& job : plan.runs[0].jobs) sizes.push_back(job.logical);
  fail_bytes = ex::build_batch_arena_layout(sizes, plan.runs[0].alignment, "test arena").bytes;
  injected = 0;
  auto compressed = tensors_split_compress(req);
  CompressionPackageOwner package(std::move(compressed.package));
  require(injected == 1 && compressed.report->batch_planner.oom_retry_count == 1,
          "controlled arena allocation failure must trigger group retry");
  require(compressed.report->batch_planner.executed_batches.size() == 2,
          "both retry leaves must execute");
  verify(package.get(), words);

  // A non-divisible arena failure terminates, then the same API still works.
  auto single = request(input.ptr, 1);
  sizes.resize(2);
  fail_bytes = ex::build_batch_arena_layout(sizes, plan.runs[0].alignment, "single arena").bytes;
  injected = 0;
  bool failed = false;
  try {
    auto result = tensors_split_compress(single);
    free_compression_package(result.package);
  } catch (const std::exception&) {
    failed = true;
  }
  require(failed && injected == 1, "single-group failure must propagate");
  auto recovered = tensors_split_compress(single);
  CompressionPackageOwner recovery(std::move(recovered.package));
  verify(recovery.get(), words);

  req.package_buffer_allocator = [](PackagePayloadKind, std::size_t,
                                    MemoryLocation) -> OwnedBuffer {
    throw std::runtime_error("controlled final payload allocation failure");
  };
  failed = false;
  try {
    auto result = tensors_split_compress(req);
    free_compression_package(result.package);
  } catch (const std::exception& error) {
    failed = std::string(error.what()).find("controlled final payload") != std::string::npos;
  }
  require(failed, "final payload allocation failure must propagate without fallback");
  req.package_buffer_allocator = {};
  auto after_failure = tensors_split_compress(req);
  CompressionPackageOwner after(std::move(after_failure.package));
  verify(after.get(), words);

  req.compression_mode = CompressionMode::DIRECT;
  req.tensors[1].precision = TensorPrecision::FP16;
  req.tensors[1].storage_byte_size = 66;
  meta = top::package::build_representation_meta(req, pl::make_tensor_plan(req, false));
  plan = pl::make_execution_plan(meta, req.scheduler_opts, nullptr, true, false);
  require(plan.runs.size() == 2, "DIRECT effective input types must use separate codec runs");
  require(plan.runs[0].options.codec_opts.data_type != plan.runs[1].options.codec_opts.data_type,
          "DIRECT type key");
  // Reporting must not introduce host waits. Count only BFTC calls wrapped by
  // this executable, not vendor-internal runtime behavior.
  auto measured = request(input.ptr);
  std::size_t normal_waits = 0;
  for (bool reports : {false, true}) {
    measured.report_opts.generate_report = reports;
    event_waits = stream_waits = 0;
    auto result = tensors_split_compress(measured);
    require(event_waits == 0, "report timestamps must not add cudaEventSynchronize");
    if (!reports)
      normal_waits = stream_waits;
    else
      require(stream_waits == normal_waits, "reports must not add stream synchronization");
    CompressionPackageOwner held(std::move(result.package));
    verify(held.get(), words);
  }
  auto host_copy = request(words.data(), 1);
  host_copy.compression_mode = CompressionMode::NONE;
  host_copy.output_location = MemoryLocation::HOST;
  event_waits = stream_waits = 0;
  auto copied = tensors_split_compress(host_copy);
  require(stream_waits == 0 && event_waits == 0, "host-only NONE copy must not wait on CUDA");
  CompressionPackageOwner host_package(std::move(copied.package));
  verify(host_package.get(), words);
  shutdown_workspace_pool();
}
}  // namespace

// GNU link wrapping is limited to this test executable. Production has no
// failpoint, environment switch, alternate executor, or fake CUDA extension.
extern "C" cudaError_t __real_cudaMallocAsync(void**, std::size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMallocAsync(void** pointer, std::size_t bytes,
                                              cudaStream_t stream) {
  if (fail_bytes != 0 && bytes == fail_bytes) {
    fail_bytes = 0;
    ++injected;
    *pointer = nullptr;
    return cudaErrorMemoryAllocation;
  }
  return __real_cudaMallocAsync(pointer, bytes, stream);
}

extern "C" cudaError_t __real_cudaEventSynchronize(cudaEvent_t);
extern "C" cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t event) {
  ++event_waits;
  return __real_cudaEventSynchronize(event);
}
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
  ++stream_waits;
  return __real_cudaStreamSynchronize(stream);
}

int main(int argc, char** argv) {
  try {
    pure_planner_checks();
    if (argc < 2 || std::string(argv[1]) != "--planner-only") gpu_checks();
    std::cout << "Unified execution planner/failure checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
