#include "bftc/bftc.h"
#include "common/cuda_utils.h"
#include "top/execution/memory_budget.h"
#include "top/planner/execution_plan.h"
#include "top/planner/input_staging_layout.h"
#include "top/package/package.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/low_level/size_queries.h"
#include "nvcomp_codec/low_level/utils.h"
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace bftc;
namespace pl = bftc::top::planner;
namespace ex = bftc::top::execution;
namespace {
std::size_t queries = 0, deny_from = 0, allocation_calls = 0;
std::size_t stream_waits = 0, event_creates = 0;
std::size_t fail_prefetch_bytes = 0, prefetch_failures = 0;
struct Allocation {
  std::size_t bytes, query;
};
std::vector<Allocation> allocations;
void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

void pure_checks() {
  require(pl::reusable_capacity_limit(120, 1000) == 180, "reuse surplus is capped at 50 percent");
  require(pl::reusable_capacity_limit(120, 8) == 128, "planner headroom clips surplus");
  require(pl::reusable_capacity_limit(3, 99) == 4, "odd byte thresholds round down");
  require(pl::reusable_capacity_limit(0, 99) == 0, "empty allocation has no surplus");
  require(pl::reusable_capacity_limit(std::numeric_limits<std::size_t>::max(), 99) ==
          std::numeric_limits<std::size_t>::max(), "surplus arithmetic cannot overflow");
  require(pl::reuse_surplus_budget(100, 101, 0) == 0 &&
          pl::reuse_surplus_budget(100, 30, 80) == 0, "soft overflow grants no optional capacity");
  require(common::constrained_host_available(100, 80, 30) == 50, "cgroup headroom limits available RAM");
  require(common::constrained_host_available(100, 80, 90) == 0, "over-limit cgroup has no headroom");
  require(pl::input_staging_bytes(0) == 0 && pl::input_staging_bytes(1) == 256 &&
          pl::input_staging_bytes(257) == 512, "staging padding is part of admission");
  const auto host = common::query_host_memory();
  require(host.available_bytes <= host.system_available_bytes &&
          host.system_available_bytes <= host.total_bytes, "host snapshot is internally consistent");
  pl::ExecutionPlan plan;
  plan.prefetch = true;
  plan.budget = 100;
  plan.runs.resize(2);
  pl::BatchMemoryEstimateBreakdown memory;
  memory.variable_bytes = memory.non_workspace_variable_bytes = 40;
  plan.batches = {{0, {0, 1, memory}, {0}}, {1, {0, 1, memory}, {1}}};
  pl::RuntimeMemorySnapshot state{100, 30, {{}, {}}};
  {
    pl::BatchAdmission admitted;
    admitted.batches = {plan.batches[0]};
    admitted.additional_bytes = 40;
    auto grant = pl::round_reuse_surplus(plan, state, admitted, 0, nullptr);
    require(grant == 30, "current batch necessities precede optional cached surplus");
    auto next = plan.batches[1];
    next.staging_bytes = 20;
    require(pl::round_reuse_surplus(plan, state, admitted, 0, &next) == 10,
            "next input upload is reserved before reuse surplus");
    next.range.breakdown.variable_bytes = next.range.breakdown.non_workspace_variable_bytes = 65;
    require(pl::round_reuse_surplus(plan, state, admitted, 0, &next) == 5,
            "prefetched batch future compute also constrains surplus");
    state.free_bytes = 40;
    require(pl::round_reuse_surplus(plan, state, admitted, 0, nullptr) == 30,
            "already allocated cache capacity does not subtract new free-memory bytes");
    state.free_bytes = 100;
  }
  {
    auto split_plan = plan;
    split_plan.budget = 70;
    split_plan.reuse_split_input = true;
    auto current = plan.batches.front();
    current.staging_bytes = 32;
    auto next = current;
    next.staging_bytes = 24;
    next.range.breakdown.variable_bytes = next.range.breakdown.non_workspace_variable_bytes = 50;
    pl::RuntimeMemorySnapshot live{100, 10, {{}, {}}};
    pl::PendingBatches queue{next};
    require(pl::prepare_prefetch(split_plan, queue, live, current, 60, 0),
            "split prefetch reuses current input capacity without a second reservation");
    split_plan.reuse_split_input = false;
    queue = {next};
    require(!pl::prepare_prefetch(split_plan, queue, live, current, 60, 0),
            "DIRECT cannot allocate a second slot through the same exhausted budget");
    live.live_owned_bytes = 42;
    live.reusable_staging_bytes = 32;
    queue = {next};
    const auto reused = pl::admit_batch(split_plan, queue, live);
    require(reused.batches.size() == 1 && reused.additional_bytes == 26,
            "persistent fitting slot is charged once, not credited as free memory");
    split_plan.reuse_split_input = true;
    split_plan.budget = 200;
    next.staging_bytes = 48;
    next.range.breakdown.variable_bytes = next.range.breakdown.non_workspace_variable_bytes = 75;
    queue = {next};
    live = {150, 64, {{}, {}}};
    require(pl::prepare_prefetch(split_plan, queue, live, current, 20, 64),
            "a smaller resident batch must not shrink the reusable slot capacity");
  }
  auto prepared = plan.batches[0];
  prepared.staging_bytes = 10;
  pl::PendingBatches prepared_queue{prepared};
  pl::RuntimeMemorySnapshot tight{20, 100, {{}, {}}};
  require(pl::admit_batch(plan, prepared_queue, tight, 10).batches.empty() &&
          prepared_queue.size() == 1, "staged credit cannot pay for unallocated workspace");
  auto pending = pl::pending_batches(plan);
  auto first = pl::admit_batch(plan, pending, state);
  require(first.batches.size() == 1 && first.additional_bytes == 40,
          "global soft budget admission");
  state.free_bytes = 39;
  auto blocked = pl::admit_batch(plan, pending, state);
  require(blocked.batches.empty() && blocked.minimum_required_bytes == 40,
          "physical budget must block singleton");
  require(pl::has_pending_batches(pending), "blocked tasks must not be consumed");
  state.free_bytes = 40;
  state.live_owned_bytes = 1000;
  require(pl::admit_batch(plan, pending, state).batches.size() == 1,
          "soft overflow can advance only when physical space fits");
  pl::BatchMemoryRetainedWorkspace existing;
  existing.codec_bytes = 20;
  auto batch = plan.batches[0];
  batch.range.breakdown.non_workspace_variable_bytes = 10;
  batch.range.breakdown.retained_workspace_bytes = 20;
  batch.range.breakdown.retained_workspace.codec_bytes = 20;
  require(pl::batch_allocation_reservation(batch, existing) == 10,
          "reuse capacity is not charged twice");
  batch.range.breakdown.retained_workspace.codec_bytes = 30;
  require(pl::batch_allocation_reservation(batch, existing) == 40,
          "growth reserves full replacement");
  require(pl::assembly_allocation_reservation(80, 7) == 87,
          "assembly reservation includes gather scratch");
  // BOTH views in the same slab must count its capacity once, not per field.
  ex::MemoryBudget ledger(0);
  nvcomp_codec::BatchedCompressedBuffer result;
  auto* base = reinterpret_cast<void*>(0x1000);
  result.device_chunks = {{base, 20}, {reinterpret_cast<void*>(0x1020), 20}};
  result.owned_device_allocations = {{{base, 128}, 0, 2}};
  ledger.observe(result);
  require(ledger.bytes(ex::MemoryRole::RETAINED) == 128, "aliased slab capacity counted once");
  ledger.observe(base, 96, ex::MemoryRole::ARENA);
  require(ledger.bytes() == 96 && ledger.bytes(ex::MemoryRole::RETAINED) == 0 &&
          ledger.active_bytes(ex::MemoryRole::ARENA) == 96, "replacement updates all counters");
  ledger.observe(base, 96, ex::MemoryRole::ARENA);
  require(ledger.bytes() == 96, "observing the same owner does not double charge");
}

CompressTensorViewsRequest request(void* data) {
  CompressTensorViewsRequest req;
  req.compression_mode = CompressionMode::BOTH;
  req.output_location = MemoryLocation::HOST;
  req.scheduler_opts.workspace_reuse = 0;
  req.scheduler_opts.batch_memory_fraction = 1e-8;
  for (std::size_t i = 0; i < 3; ++i)
    req.tensors.push_back({data, 132, TensorPrecision::FP32, make_contiguous_layout(33),
                           "tensor" + std::to_string(i), "", i});
  return req;
}
void gpu_checks() {
  for (auto algorithm : {CodecAlgorithm::ANS, CodecAlgorithm::BITCOMP, CodecAlgorithm::CASCADED,
                         CodecAlgorithm::GDEFLATE, CodecAlgorithm::DEFLATE, CodecAlgorithm::LZ4,
                         CodecAlgorithm::SNAPPY, CodecAlgorithm::ZSTD}) {
    CodecOptions opts;
    opts.algorithm = algorithm;
    namespace ll = nvcomp_codec::low_level;
    for (auto bytes : {std::size_t{0}, std::size_t{1}, std::size_t{65536},
                        std::size_t{65537}, std::size_t{2097159}}) {
      const auto alignment = ll::low_level_payload_alignment(opts);
      std::size_t iterative = 0;
      for (std::size_t offset = 0; offset < bytes;) {
        const auto n = std::min(opts.chunk_size, bytes - offset);
        iterative = ll::align_up(iterative, alignment) + ll::low_level_compress_output_bound(opts, n);
        offset += n;
      }
      require(ll::low_level_intermediate_chunk_slab_bound_bytes(opts, bytes) == iterative,
              "constant-time slab bound matches iterative query including tails");
      const auto packed = bytes ? ll::align_up(ll::low_level_packed_header_bytes(
          ll::low_level_chunk_count_for_bytes(bytes, opts.chunk_size)), alignment) + iterative : 0;
      require(ll::low_level_packed_tensor_bound_bytes(opts, bytes) == packed,
              "constant-time packed bound matches original layout");
    }
  }
  // Reused pointers must not be erased by an older retirement; ready events
  // must be reusable without waiting or creating one event per batch forever.
  {
    ex::MemoryBudget ledger(0);
    auto* ptr = reinterpret_cast<void*>(0x1000);
    ledger.observe(ptr, 64, ex::MemoryRole::STAGING);
    ledger.retire({ptr, ptr}, nullptr);
    require(ledger.bytes() == 64 && ledger.active_bytes(ex::MemoryRole::STAGING) == 0,
            "pending frees remain charged but are no longer active owners");
    ledger.observe(ptr, 32, ex::MemoryRole::ARENA);
    common::check_cuda(cudaStreamSynchronize(nullptr), "ledger retirement");
    ledger.collect();
    require(ledger.bytes() == 32 && ledger.active_bytes(ex::MemoryRole::ARENA) == 32,
            "stale retirement must not remove a reused pointer");
    event_creates = 0;
    ledger.retire({ptr}, nullptr);
    common::check_cuda(cudaStreamSynchronize(nullptr), "ledger event reuse");
    ledger.collect();
    require(ledger.bytes() == 0 && ledger.bytes(ex::MemoryRole::ARENA) == 0 &&
            event_creates == 0, "completed retirement event reused and counters cleared");
  }
  common::DeviceBufferOwner input(132);
  common::check_cuda(cudaMemset(input.ptr, 0x17, 132), "test input");
  auto req = request(input.ptr);
  {
    auto three = req;
    three.scheduler_opts.batch_memory_fraction = 0.9;
    auto meta = top::package::build_representation_meta(three, pl::make_tensor_plan(three, false));
    auto plan = pl::make_execution_plan(meta, three.scheduler_opts, nullptr, pl::BatchMemoryOperation::COMPRESS, false, {256,256,256});
    auto two = three;
    two.tensors.resize(2);
    auto meta2 = top::package::build_representation_meta(two, pl::make_tensor_plan(two, false));
    auto plan2 = pl::make_execution_plan(meta2, two.scheduler_opts, nullptr, pl::BatchMemoryOperation::COMPRESS, false, {256,256});
    auto cost = pl::batch_allocation_reservation(plan2.batches.front(), {});
    plan.prefetch = false;
    plan.rounds.clear();
    plan.budget = 768 + cost - 512;
    pl::RuntimeMemorySnapshot state{cost - 512, 768, {{}}};
    auto queue = pl::pending_batches(plan);
    auto chosen = pl::admit_batch(plan, queue, state, 768);
    require(chosen.batches.size() == 1 && chosen.batches[0].groups.size() == 2 &&
            queue.front().groups.size() == 1, "greedy prefix retains already-staged suffix without reupload");
  }
  auto warm = tensors_split_compress(req);
  free_compression_package(warm.package);
  for (bool reports : {false, true}) {
    req.report_opts.generate_report = reports;
    // Deny all allocations before the first data-path batch.
    queries = allocation_calls = 0;
    deny_from = 1;
    allocations.clear();
    bool rejected = false;
    try {
      auto r = tensors_split_compress(req);
      free_compression_package(r.package);
    } catch (const std::exception& e) {
      rejected = std::string(e.what()).find("compression round") != std::string::npos;
    }
    deny_from = 0;
    require(rejected && allocation_calls == 0,
            "admission must reject before allocating, with reports on/off");

    // Capture the final payload allocation's preceding memory check, then
    // deny that check on an otherwise identical run. No GPU exhaustion.
    auto device_output = req;
    device_output.output_location = MemoryLocation::DEVICE;
    queries = 0;
    allocations.clear();
    auto baseline = tensors_split_compress(device_output);
    const auto final_size = baseline.package.sm_payload.bytes;
    std::size_t gate = 0;
    for (const auto& allocation : allocations)
      if (allocation.bytes == final_size) gate = allocation.query;
    free_compression_package(baseline.package);
    require(gate != 0, "final allocation must have a preceding budget check");
    queries = 0;
    allocations.clear();
    deny_from = gate;
    rejected = false;
    try {
      auto r = tensors_split_compress(device_output);
      free_compression_package(r.package);
    } catch (const std::exception& e) {
      rejected = std::string(e.what()).find("final payload assembly") != std::string::npos;
    }
    deny_from = 0;
    require(rejected, "actual-size assembly guard must run with reports on/off");
    require(std::none_of(allocations.begin(), allocations.end(),
                         [&](const auto& x) { return x.query >= gate; }),
            "no final allocation after failed admission");
    auto recovered = tensors_split_compress(req);
    free_compression_package(recovered.package);
  }
  // Direct HOST assembly must honor its allocator without a final GPU payload.
  std::size_t host_allocations = 0;
  req.package_buffer_allocator = [&](PackagePayloadKind, std::size_t size, MemoryLocation location) {
    require(location == MemoryLocation::HOST, "host allocator must not allocate GPU temporaries");
    ++host_allocations;
    auto storage = std::make_shared<std::vector<std::uint8_t>>(size);
    OwnedBuffer out;
    out.ptr = size ? storage->data() : nullptr;
    out.bytes = size; out.location = location; out.ownership = BufferOwnership::EXTERNAL;
    out.owner = storage;
    return out;
  };
  auto host_owned = tensors_split_compress(req);
  require(host_allocations == 2 && host_owned.package.exp_payload.owner &&
          host_owned.package.sm_payload.owner, "both CPU fields retain caller allocation owners");
  free_compression_package(host_owned.package);
  req.package_buffer_allocator = {};
  {
    // Exercise a genuine cold allocation failure, not a hit in a workspace
    // cached by an earlier test. Live buffers are not affected by shutdown.
    common::shutdown_workspace_reuse_pool();
    std::vector<float> first(16385, 1.25f);
    std::vector<std::uint16_t> next(1003, 0x3c00);
    CompressTensorViewsRequest pipeline;
    pipeline.compression_mode = CompressionMode::DIRECT;
    pipeline.scheduler_opts.workspace_reuse = 1;
    pipeline.report_opts.generate_report = true;
    pipeline.tensors = {
        {first.data(), first.size() * 4, TensorPrecision::FP32,
         make_contiguous_layout(first.size()), "first", "", 0},
        {next.data(), next.size() * 2, TensorPrecision::FP16,
         make_contiguous_layout(next.size()), "next", "", 1}};
    fail_prefetch_bytes = pl::input_staging_bytes(next.size() * 2);
    prefetch_failures = 0;
    auto recovered = tensors_split_compress(pipeline);
    fail_prefetch_bytes = 0;
    require(prefetch_failures == 1 && recovered.report->batch_planner.prefetch_deferred_count == 1,
            "prefetch allocation failure defers only lookahead and preserves current computation");
    require(recovered.report->batch_planner.input_slot_count == 1 &&
            recovered.report->batch_planner.input_slot_fallback_count == 1 &&
            recovered.report->batch_planner.input_slot_reuse_count == 1,
            "failed second physical slot falls back to reusing the first");
    free_compression_package(recovered.package);
  }
  // Reused codec sessions keep host descriptors alive, while device workspace
  // retirement must not add a host wait before final assembly.
  for (auto execution : {ExecutionMode::SEQUENTIAL, ExecutionMode::MULTI_STREAM}) {
    for (bool reports : {false, true}) {
      auto fast = request(input.ptr);
      fast.output_location = MemoryLocation::DEVICE;
      fast.scheduler_opts.execution_mode = execution;
      fast.scheduler_opts.workspace_reuse = 1;
      fast.scheduler_opts.batch_memory_fraction = 0.5;
      fast.report_opts.generate_report = reports;
      stream_waits = 0;
      auto result = tensors_split_compress(fast);
      const auto batches = execution == ExecutionMode::SEQUENTIAL ? 3 : 1;
      require(stream_waits == batches + 1,
              "one size wait per batch and one terminal wait, no assembly barrier");
      free_compression_package(result.package);
      auto host_fast = fast;
      host_fast.output_location = MemoryLocation::HOST;
      stream_waits = 0;
      auto host_result = tensors_split_compress(host_fast);
      require(stream_waits == batches + 1, "HOST output shares the one terminal completion wait");
      if (reports) require(host_result.report->batch_planner.assembly_device_copy_bytes == 0,
                            "HOST payload avoids an intermediate GPU gather");
      free_compression_package(host_result.package);
      fast.package_buffer_allocator = [](PackagePayloadKind, std::size_t, MemoryLocation) -> OwnedBuffer {
        throw std::runtime_error("controlled final allocator failure after retirement");
      };
      bool failed = false;
      try {
        auto bad = tensors_split_compress(fast);
        free_compression_package(bad.package);
      } catch (const std::exception& error) {
        failed = std::string(error.what()).find("controlled final allocator failure") != std::string::npos;
      }
      require(failed, "exceptional cleanup after device retirement");
      fast.package_buffer_allocator = {};
      auto recovered = tensors_split_compress(fast);
      free_compression_package(recovered.package);
    }
  }
  // Public single-buffer APIs retain a backend boundary and carry the sidecar.
  CodecOptions opts;
  auto encoded = compress_device_buffer(static_cast<const uint8_t*>(input.ptr), 132, opts, nullptr);
  common::DeviceBufferOwner output(132);
  decompress_device_buffer(encoded.compressed, static_cast<uint8_t*>(output.ptr), 132, opts,
                           nullptr);
  std::vector<uint8_t> actual(132);
  common::check_cuda(cudaMemcpy(actual.data(), output.ptr, actual.size(), cudaMemcpyDeviceToHost),
                     "read codec result");
  require(std::all_of(actual.begin(), actual.end(), [](auto x) { return x == 0x17; }),
          "single-buffer sidecar round-trip");
  free_codec_result(encoded);
  auto empty = compress_device_buffer(nullptr, 0, opts, nullptr);
  decompress_device_buffer(empty.compressed, nullptr, 0, opts, nullptr);
  free_codec_result(empty);
}
}  // namespace
extern "C" cudaError_t __real_cudaMemGetInfo(std::size_t*, std::size_t*);
extern "C" cudaError_t __wrap_cudaMemGetInfo(std::size_t* free, std::size_t* total) {
  const auto status = __real_cudaMemGetInfo(free, total);
  ++queries;
  if (status == cudaSuccess && deny_from && queries >= deny_from) *free = 0;
  return status;
}
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
  ++stream_waits;
  return __real_cudaStreamSynchronize(stream);
}
extern "C" cudaError_t __real_cudaEventCreateWithFlags(cudaEvent_t*, unsigned int);
extern "C" cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
  ++event_creates;
  return __real_cudaEventCreateWithFlags(event, flags);
}
extern "C" cudaError_t __wrap_cudaMalloc(void** ptr, std::size_t bytes) {
  ++allocation_calls;
  allocations.push_back({bytes, queries});
  return __real_cudaMalloc(ptr, bytes);
}
extern "C" cudaError_t __real_cudaMallocAsync(void**, std::size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMallocAsync(void** ptr, std::size_t bytes, cudaStream_t stream) {
  if (bytes == fail_prefetch_bytes && prefetch_failures == 0) {
    ++prefetch_failures;
    *ptr = nullptr;
    return cudaErrorMemoryAllocation;
  }
  ++allocation_calls;
  allocations.push_back({bytes, queries});
  return __real_cudaMallocAsync(ptr, bytes, stream);
}
int main(int argc, char** argv) {
  try {
    pure_checks();
    if (argc < 2 || std::string(argv[1]) != "--planner-only") gpu_checks();
    std::cout << "Memory admission, alias accounting, assembly denial and recovery passed\n";
  } catch (const std::exception& e) {
    deny_from = 0;
    std::cerr << e.what() << '\n';
    return 1;
  }
}
