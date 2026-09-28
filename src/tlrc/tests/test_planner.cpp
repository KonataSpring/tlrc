#include "test_support.h"
#include "top/planner/decompress_plan.h"
#include "top/planner/execution_plan.h"
#include "nvcomp_codec/common/option_domains.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/low_level/size_queries.h"
#include "nvcomp_codec/low_level/utils.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace {
using namespace tlrc;
namespace pl = tlrc::top::planner;
namespace ll = tlrc::nvcomp_codec::low_level;

TlrPackageMeta selection_metadata() {
  TlrPackageMeta meta;
  meta.compression_mode = CompressionMode::NONE;
  meta.tensor_count = 2;
  meta.original_packed_storage_bytes = 16;
  meta.exp_payload_bytes = 16;
  for (std::size_t i = 0; i < 2; ++i) {
    TensorPartDescriptor desc;
    desc.name = i ? "second" : "first";
    desc.layer_name = i ? "layer-b" : "layer-a";
    desc.tensor_index = i;
    desc.precision = TensorPrecision::BF16;
    desc.layout = make_contiguous_layout(4);
    desc.source_storage_byte_size = 8;
    desc.exp_logical_bytes = desc.exp_stored_bytes = 8;
    desc.exp_payload_offset = i * 8;
    meta.tensors.push_back(std::move(desc));
  }
  return meta;
}

TEST(PlannerCpu, PreparedStructureReusesAcrossObjectsIdentitiesAndEquivalentSelections) {
  const auto original = selection_metadata();
  const auto first = pl::get_prepared_decompress_plan(original, {});
  DecodeRequest request;
  request.package.meta = original;
  auto& meta = request.package.meta;
  ASSERT_NE(meta.tensors.data(), original.tensors.data());
  for (std::size_t i = 0; i < meta.tensors.size(); ++i) {
    meta.tensors[i].name = "new-" + std::to_string(i);
    meta.tensors[i].layer_name = "new-layer";
    meta.tensors[i].tensor_index = i + 7;
  }
  const auto current = pl::get_prepared_decompress_plan(meta, {});
  EXPECT_EQ(first.plan, current.plan);
  EXPECT_TRUE(current.plan->tasks[0].desc.name.empty());
  EXPECT_TRUE(current.plan->tasks[0].desc.layer_name.empty());
  EXPECT_EQ(current.selected_descs[0], &meta.tensors[0]);

  DecompressSelection selection;
  selection.decompress_all = 0;
  selection.tensor_names = {"new-1", "new-0", "new-1"};
  EXPECT_EQ(first.plan, pl::get_prepared_decompress_plan(meta, selection).plan);
  selection.tensor_names.clear();
  selection.tensor_indices = {8, 7, 7};
  EXPECT_EQ(first.plan, pl::get_prepared_decompress_plan(meta, selection).plan);
  selection.tensor_indices.clear();
  selection.layer_names = {"new-layer"};
  EXPECT_EQ(first.plan, pl::get_prepared_decompress_plan(meta, selection).plan);

  // Header codec policy is consumed afresh by execution, not cached in this template.
  meta.codec_opts.algorithm = CodecAlgorithm::LZ4;
  EXPECT_EQ(first.plan, pl::get_prepared_decompress_plan(meta, {}).plan);
  for (std::size_t i : {1u, 0u}) {
    const auto& d = meta.tensors[i];
    request.outputs.push_back({nullptr, d.source_storage_byte_size, d.precision, d.layout,
                               "", "", d.tensor_index});
  }
  const auto bound = pl::make_decompress_into_plan(request, current, false);
  EXPECT_EQ(bound.tasks[0].info.name, "new-0");
  EXPECT_EQ(bound.tasks[0].info.layer_name, "new-layer");
  EXPECT_EQ(bound.tasks[0].info.tensor_index, 7u);
  EXPECT_EQ(bound.tasks[0].output_index, 1u);
  EXPECT_EQ(bound.tasks[1].output_index, 0u);
  EXPECT_EQ(bound.tasks[0].package_desc, &meta.tensors[0]);
  EXPECT_EQ(bound.tasks[1].compact_output_byte_offset, 8u);
}

TEST(PlannerCpu, SelectionUsesCurrentNamesAndIgnoresUnselectedStructure) {
  auto meta = selection_metadata();
  DecompressSelection selection;
  selection.decompress_all = 0;
  selection.tensor_names = {"first"};
  const auto first = pl::get_prepared_decompress_plan(meta, selection);
  meta.tensors[1].source_storage_byte_size = 100;
  meta.tensors[1].name = "unselected";
  meta.original_packed_storage_bytes += 92;
  EXPECT_EQ(first.plan, pl::get_prepared_decompress_plan(meta, selection).plan);
  meta.tensors[0].name = "renamed";
  EXPECT_THROW(pl::get_prepared_decompress_plan(meta, selection), std::invalid_argument);
  selection.tensor_names = {"renamed"};
  EXPECT_EQ(first.plan, pl::get_prepared_decompress_plan(meta, selection).plan);
  std::swap(meta.tensors[0].name, meta.tensors[1].name);
  const auto swapped = pl::get_prepared_decompress_plan(meta, selection);
  EXPECT_EQ(swapped.selected_descs[0], &meta.tensors[1]);
  EXPECT_NE(first.plan, swapped.plan);
  selection.tensor_names.clear();
  selection.layer_names = {"layer-a"};
  EXPECT_EQ(first.plan, pl::get_prepared_decompress_plan(meta, selection).plan);
  std::swap(meta.tensors[0].layer_name, meta.tensors[1].layer_name);
  EXPECT_EQ(swapped.plan, pl::get_prepared_decompress_plan(meta, selection).plan);
  selection.layer_names = {"missing"};
  EXPECT_THROW(pl::get_prepared_decompress_plan(meta, selection), std::invalid_argument);
}

TEST(PlannerCpu, PreparedStructureChecksLayoutOffsetsKindsAndSidecars) {
  const auto original = selection_metadata();
  const auto first = pl::get_prepared_decompress_plan(original, {});
  const std::vector<std::function<void(TensorPartDescriptor&)>> changes = {
      [](auto& d) { d.precision = TensorPrecision::FP16; },
      [](auto& d) { d.layout.sizes[0]++; },
      [](auto& d) { d.layout.strides[0]++; },
      [](auto& d) { d.layout.storage_offset++; },
      [](auto& d) { d.layout.is_contiguous = !d.layout.is_contiguous; },
      [](auto& d) { d.source_storage_byte_size++; },
      [](auto& d) { d.source_storage_byte_offset++; },
      [](auto& d) { d.exp_payload_offset++; },
      [](auto& d) { d.sm_payload_offset++; },
      [](auto& d) { d.exp_logical_bytes++; },
      [](auto& d) { d.exp_stored_bytes++; },
      [](auto& d) { d.sm_logical_bytes++; },
      [](auto& d) { d.sm_stored_bytes++; },
      [](auto& d) { d.exp_storage_kind = StoredPartKind::RAW; },
      [](auto& d) { d.sm_storage_kind = StoredPartKind::COMPRESSED; },
      [](auto& d) { d.exp_codec_data_type = DataType::SHORT; },
      [](auto& d) { d.direct_byte_fallback = true; },
      [](auto& d) { d.exp_low_level_subchunk_compressed_sizes = {4, 4}; },
      [](auto& d) { d.sm_low_level_subchunk_compressed_sizes = {4, 4}; }};
  // Unit-test structural matching independently of public metadata validation.
  for (std::size_t i = 0; i < changes.size(); ++i) {
    SCOPED_TRACE(i);
    auto changed = original;
    changes[i](changed.tensors[0]);
    EXPECT_NE(first.plan, pl::get_prepared_decompress_plan(changed, {}).plan);
  }
  auto inactive_axis = original;
  inactive_axis.tensors[0].layout.sizes[7] = 123;
  EXPECT_EQ(first.plan, pl::get_prepared_decompress_plan(inactive_axis, {}).plan);
  auto reordered = original;
  std::swap(reordered.tensors[0], reordered.tensors[1]);
  EXPECT_NE(first.plan, pl::get_prepared_decompress_plan(reordered, {}).plan);
}

TEST(PlannerCpu, PreparedCacheEvictsWithoutInvalidatingLiveTemplates) {
  auto meta = selection_metadata();
  meta.tensors[0].source_storage_byte_size = 1000;
  const auto first = pl::get_prepared_decompress_plan(meta, {});
  for (std::size_t i = 1; i <= 128; ++i) {
    meta.tensors[0].source_storage_byte_size = 1000 + i;
    pl::get_prepared_decompress_plan(meta, {});
  }
  EXPECT_EQ(first.plan->tasks[0].desc.source_storage_byte_size, 1000u);
  meta.tensors[0].source_storage_byte_size = 1000;
  EXPECT_NE(first.plan, pl::get_prepared_decompress_plan(meta, {}).plan);
  // A single oversized template is usable without being retained in the LRU.
  meta.tensors[0].exp_low_level_subchunk_compressed_sizes.resize(2 * 1024 * 1024, 4);
  const auto oversized = pl::get_prepared_decompress_plan(meta, {});
  EXPECT_NE(oversized.plan, pl::get_prepared_decompress_plan(meta, {}).plan);
}

TEST(PlannerCpu, ReusedWorkspaceCannotPayForSplitDescriptors) {
  for (bool reuse : {false, true}) {
    pl::ExecutionPlan plan;
    plan.groups.resize(4);
    plan.runs.resize(1);
    auto& run = plan.runs[0];
    run.planner.operation = pl::BatchMemoryOperation::COMPRESS;
    for (std::size_t i = 0; i < plan.groups.size(); ++i) {
      auto& group = plan.groups[i];
      group.split = true;
      group.transform_workspace_bytes = 128;
      group.staging_bytes = 20;
      group.output_staging_bytes = 8;
      pl::PartPlan job;
      job.tensor = i;
      run.jobs.push_back(job);
      run.group_ends.push_back(i + 1);
    }
    pl::BatchMemoryEstimateBreakdown memory;
    memory.exp_tmp_bytes = memory.split_phase_bytes = 64;
    memory.codec_phase_bytes = 4160;
    memory.pack_phase_bytes = memory.variable_bytes = 4192;
    memory.non_workspace_variable_bytes = reuse ? 96 : 4192;
    if (reuse) {
      memory.retained_workspace.codec_bytes = memory.retained_workspace_bytes = 4096;
    }
    // Explicit cached ranges isolate admission arithmetic from vendor queries.
    run.range_estimates.emplace(std::make_pair(0u, 2u), memory);
    run.range_estimates.emplace(std::make_pair(2u, 4u), memory);
    pl::BatchPlan parent{0, {0, 4, memory}, {0, 1, 2, 3}};
    const auto children = pl::bisect_batch(plan, parent);
    ASSERT_EQ(children.size(), 2u);
    for (const auto& child : children) {
      EXPECT_EQ(child.range.breakdown.split_phase_bytes, 376u);
      EXPECT_EQ(child.range.breakdown.variable_bytes, 4248u);
      EXPECT_EQ(pl::batch_allocation_reservation(child, memory.retained_workspace),
                reuse ? 376u : 4248u);
    }
    auto single = memory;
    single.exp_tmp_bytes = single.split_phase_bytes = 32;
    single.codec_phase_bytes = 4128;
    single.pack_phase_bytes = single.variable_bytes = 4144;
    single.non_workspace_variable_bytes = reuse ? 48 : 4144;
    run.range_estimates.emplace(std::make_pair(0u, 1u), single);
    run.range_estimates.emplace(std::make_pair(1u, 2u), single);
    for (const auto& child : pl::bisect_batch(plan, children.front())) {
      EXPECT_EQ(child.range.breakdown.split_phase_bytes, 60u);
      EXPECT_EQ(pl::batch_allocation_reservation(child, single.retained_workspace),
                reuse ? 76u : 4172u);
    }
  }
}

using PlannerCuda = tlrc::test::CudaTest;

TEST_F(PlannerCuda, CachedDecodeRebindsSelectionOutputsAndReports) {
  std::vector<std::uint16_t> a(33, 0x3f80), b(33, 0x4000);
  for (auto mode : {CompressionMode::NONE, CompressionMode::EXP, CompressionMode::SM,
                    CompressionMode::BOTH, CompressionMode::DIRECT}) {
    SCOPED_TRACE(static_cast<int>(mode));
    EncodeRequest encode_request;
    encode_request.compression_mode = mode;
    encode_request.output_location = MemoryLocation::HOST;
    encode_request.tensors = {
        {a.data(), a.size() * 2, TensorPrecision::BF16, make_contiguous_layout(a.size()), "a", "layer", 0},
        {b.data(), b.size() * 2, TensorPrecision::BF16, make_contiguous_layout(b.size()), "b", "layer", 1}};
    TlrPackageOwner owner(encode(encode_request).package);
    const auto cached = pl::get_prepared_decompress_plan(owner->meta, {});
    DecodeRequest request;
    request.package = owner.get();
    request.report_opts.generate_report = 1;
    auto& meta = request.package.meta;
    meta.tensors[0].name = "renamed-b";
    meta.tensors[1].name = "renamed-a";
    meta.tensors[0].tensor_index = 7;
    meta.tensors[1].tensor_index = 8;
    request.selection.decompress_all = 0;
    request.selection.tensor_names = {"renamed-a", "renamed-b"};
    EXPECT_EQ(cached.plan, pl::get_prepared_decompress_plan(meta, request.selection).plan);
    std::vector<std::uint16_t> out_a(a.size()), out_b(b.size());
    request.outputs = {
        {out_b.data(), out_b.size() * 2, TensorPrecision::BF16, make_contiguous_layout(b.size()), "output-b", "", 8},
        {out_a.data(), out_a.size() * 2, TensorPrecision::BF16, make_contiguous_layout(a.size()), "output-a", "", 7}};
    auto result = decode(request);
    EXPECT_EQ(out_a, a);
    EXPECT_EQ(out_b, b);
    ASSERT_TRUE(result.report.has_value());
    ASSERT_EQ(result.report->per_tensor.size(), 2u);
    EXPECT_EQ(result.report->per_tensor[0].name, "renamed-b");
    EXPECT_EQ(result.report->per_tensor[0].tensor_index, 7u);
    EXPECT_EQ(result.report->per_tensor[1].name, "renamed-a");
    request.selection.tensor_names = {"a"};
    EXPECT_THROW(decode(request), std::invalid_argument);
  }
  shutdown_workspace_pool();
}

TEST_F(PlannerCuda, RestoreDoesNotReservePackageAssembly) {
  std::vector<std::uint16_t> values(33, 0x3f80);
  EncodeRequest request;
  request.output_location = MemoryLocation::HOST;
  for (std::size_t i = 0; i < 2; ++i)
    request.tensors.push_back({values.data(), values.size() * sizeof(values[0]),
        TensorPrecision::BF16, make_contiguous_layout(values.size()), std::to_string(i), "", i});
  TlrPackageOwner owner(encode(request).package);
  auto restore = pl::make_execution_plan(owner->meta, request.scheduler_opts, nullptr,
      pl::BatchMemoryOperation::DECOMPRESS, false);
  EXPECT_EQ(restore.assembly_scratch_bytes, 0u);
  EXPECT_EQ(restore.assembly_peak_bytes, 0u);
  auto device_encode = pl::make_execution_plan(owner->meta, request.scheduler_opts, nullptr,
      pl::BatchMemoryOperation::COMPRESS, false);
  EXPECT_GT(device_encode.assembly_scratch_bytes, 0u);
  auto host_encode = pl::make_execution_plan(owner->meta, request.scheduler_opts, nullptr,
      pl::BatchMemoryOperation::COMPRESS, false, {}, {}, {}, true);
  EXPECT_EQ(host_encode.assembly_scratch_bytes, 0u);
  shutdown_workspace_pool();
}

TEST_F(PlannerCuda, CombinedCodecBoundsMatchChunkLayout) {
  for (const auto& entry : nvcomp_codec::kCodecAlgorithms) {
    const auto algorithm = entry.second;
    CodecOptions options;
    options.algorithm = algorithm;
    const auto chunk = options.chunk_size;
    const auto alignment = ll::low_level_payload_alignment(options);
    for (auto bytes : {std::size_t{0}, std::size_t{1}, chunk, chunk + 17, 2 * chunk}) {
      SCOPED_TRACE(::testing::Message() << codec_algorithm_to_string(algorithm) << " bytes=" << bytes);
      std::size_t expected = 0;
      for (std::size_t offset = 0; offset < bytes; offset += chunk)
        expected = ll::checked_size_add(ll::align_up(expected, alignment),
            ll::low_level_compress_output_bound(options, std::min(chunk, bytes - offset)), "test bounds");
      const auto bounds = ll::tensor_output_bounds(options, bytes);
      EXPECT_EQ(bounds.intermediate_bytes, expected);
      const auto header = bytes ? ll::align_up(ll::low_level_packed_header_bytes(
          ll::low_level_chunk_count_for_bytes(bytes, chunk)), alignment) : 0;
      EXPECT_EQ(bounds.packed_bytes, header + expected);
    }
  }
}

TEST_F(PlannerCuda, PackWorkspaceCoversActualSmallScanAllocations) {
  EXPECT_EQ(ll::low_level_pack_subchunk_workspace_bound_bytes(0), 0u);
  EXPECT_EQ(ll::low_level_pack_subchunk_workspace_bound_bytes(1), 0u);
  for (const std::size_t count : {2u, 33u}) {
    SCOPED_TRACE(count);
    tlrc::test::DeviceBuffer input(count * 8), output(count * 8);
    tlrc::test::DeviceBuffer pointers(count * sizeof(void*)), sizes(count * sizeof(std::size_t));
    std::vector<const void*> chunks;
    for (std::size_t i = 0; i < count; ++i)
      chunks.push_back(static_cast<const std::uint8_t*>(input.get()) + i * 8);
    std::vector<std::size_t> chunk_sizes(count, 4);
    tlrc::test::check_cuda(cudaMemset(input.get(), 0x5a, count * 8));
    tlrc::test::check_cuda(cudaMemcpy(pointers.get(), chunks.data(), count * sizeof(void*), cudaMemcpyHostToDevice));
    tlrc::test::check_cuda(cudaMemcpy(sizes.get(), chunk_sizes.data(), count * sizeof(std::size_t), cudaMemcpyHostToDevice));
    ll::LowLevelPackWorkspace workspace;
    const std::vector<ll::LowLevelPackTensorDescriptor> descriptors = {
        {static_cast<std::uint8_t*>(output.get()), 0, count, 0, count * 8}};
    ll::launch_low_level_gpu_pack_async(
        descriptors,
        {pointers.get(), count * sizeof(void*)}, {sizes.get(), count * sizeof(std::size_t)},
        count, 8, &workspace, nullptr, nullptr);
    tlrc::test::check_cuda(cudaStreamSynchronize(nullptr));
    const auto actual = workspace.d_aligned_chunk_sizes.buf.bytes +
        workspace.d_chunk_prefix_offsets.buf.bytes + workspace.d_cub_temp.buf.bytes;
    EXPECT_GE(ll::low_level_pack_subchunk_workspace_bound_bytes(count), actual);
    std::vector<std::uint8_t> restored(count * 8);
    tlrc::test::check_cuda(cudaMemcpy(restored.data(), output.get(), restored.size(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < restored.size(); ++i)
      EXPECT_EQ(restored[i], i % 8 < 4 ? 0x5a : 0);
  }
}
} // namespace
