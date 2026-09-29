#include "tlrc/tlrc.h"
#include "test_support.h"
#include "nvcomp_codec/common/option_domains.h"
#include "nvcomp_codec/low_level/capabilities.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <tuple>
#include <vector>

using namespace tlrc;
using tlrc::test::check_cuda;
using TestDeviceBuffer = tlrc::test::DeviceBuffer;

class TensorCuda : public tlrc::test::CudaTest,
                   public testing::WithParamInterface<std::tuple<CompressionMode, TensorPrecision>> {
 protected:
  void TearDown() override {
    shutdown_workspace_pool();
    tlrc::test::CudaTest::TearDown();
  }
};

TEST_P(TensorCuda, BitExactLayoutsAndReports) {
  const auto [mode, precision] = GetParam();
  const auto width = storage_element_size(precision);
  for (const auto& layout : {make_contiguous_layout(65), make_tensor_layout({}, {}, 3),
                            make_tensor_layout({17}, {2}, 1), make_contiguous_layout(0)}) {
    const auto bytes = layout.required_storage_elems() * width;
    std::vector<std::uint8_t> source(std::max<std::size_t>(bytes, 1)), output(source.size(), 0xa5);
    for (std::size_t i = 0; i < source.size(); ++i) source[i] = static_cast<std::uint8_t>(i * 37 + 13);
    EncodeRequest request;
    request.compression_mode = mode;
    request.output_location = MemoryLocation::HOST;
    request.report_opts.generate_report = 1;
    request.tensors.push_back({source.data(), bytes, precision, layout, "x", "layer", 7});
    auto encoded = encode(request);
    TlrPackageOwner owner(std::move(encoded.package));
    ASSERT_TRUE(encoded.report.has_value());
    EXPECT_EQ(owner->meta.tensors.at(0).tensor_index, 7u);
    EXPECT_EQ(owner->meta.tensors.at(0).layout.rank, layout.rank);
    DecodeRequest restore;
    restore.package = owner.get();
    restore.outputs.push_back({output.data(), bytes, precision, layout, "x", "layer", 7});
    const auto decoded = decode(restore);
    EXPECT_FALSE(decoded.report.has_value());
    for (std::size_t i = 0; i < layout.numel(); ++i) {
      const auto offset = (layout.storage_offset + (layout.rank ? i * layout.strides[0] : 0)) * width;
      EXPECT_TRUE(std::equal(source.begin() + offset, source.begin() + offset + width, output.begin() + offset));
    }
  }
}
INSTANTIATE_TEST_SUITE_P(Int8Representations, TensorCuda, testing::Combine(
    testing::Values(CompressionMode::NONE, CompressionMode::DIRECT),
    testing::Values(TensorPrecision::INT8)));

INSTANTIATE_TEST_SUITE_P(AllModesAndPrecisions, TensorCuda, testing::Combine(
    testing::Values(CompressionMode::NONE, CompressionMode::EXP, CompressionMode::SM,
                    CompressionMode::BOTH, CompressionMode::DIRECT),
    testing::Values(TensorPrecision::FP32, TensorPrecision::BF16, TensorPrecision::FP16,
                    TensorPrecision::FP8_E5M2, TensorPrecision::FP8_E4M3FN)),
    ([](const testing::TestParamInfo<TensorCuda::ParamType>& info) {
      const char* modes[] = {"None", "Exp", "Sm", "Both", "Direct"};
      return std::string(modes[static_cast<int>(std::get<0>(info.param))]) + "_" +
          tensor_precision_to_string(std::get<1>(info.param));
    }));

using OperationsCuda = tlrc::test::CudaTest;
using MultiGpuCuda = tlrc::test::CudaTest;
TEST_F(MultiGpuCuda, PackageOwnerPreservesCallingDevice) {
  int count = 0;
  check_cuda(cudaGetDeviceCount(&count));
  if (count < 2) GTEST_SKIP() << "Requires two CUDA devices";
  std::vector<float> source(65, 1.0f);
  EncodeRequest request;
  request.tensors.push_back({source.data(), source.size() * sizeof(float), TensorPrecision::FP32,
      make_contiguous_layout(source.size()), "x", "", 0});
  auto encoded = encode(request);
  TlrPackageOwner owner(std::move(encoded.package));
  struct RestoreDevice { ~RestoreDevice() { cudaSetDevice(0); } } restore_device;
  check_cuda(cudaSetDevice(1));
  owner.reset();
  int current = -1;
  check_cuda(cudaGetDevice(&current));
  EXPECT_EQ(current, 1);
}

TEST_F(OperationsCuda, LocationsSchedulingAndSelection) {
  std::vector<std::uint32_t> source(65, 0x7f800001), actual(65);
  const auto bytes = source.size() * sizeof(source.front());
  TestDeviceBuffer gpu_source(bytes), gpu_output(bytes);
  check_cuda(cudaMemcpy(gpu_source.get(), source.data(), bytes, cudaMemcpyHostToDevice));
  for (bool device_input : {false, true}) for (auto location : {MemoryLocation::HOST, MemoryLocation::DEVICE})
    for (auto execution : {ExecutionMode::SEQUENTIAL, ExecutionMode::MULTI_STREAM}) {
      EncodeRequest request;
      request.output_location = location;
      request.scheduler_opts.execution_mode = execution;
      request.scheduler_opts.workspace_reuse = 1;
      for (std::size_t i = 0; i < 2; ++i)
        request.tensors.push_back({device_input ? gpu_source.get() : source.data(), bytes,
            TensorPrecision::FP32, make_contiguous_layout(source.size()), std::to_string(i), "layer", i});
      auto encoded = encode(request);
      TlrPackageOwner owner(std::move(encoded.package));
      DecodeRequest restore;
      restore.package = owner.get();
      restore.selection.decompress_all = 0;
      restore.selection.tensor_indices = {1};
      restore.outputs.push_back({gpu_output.get(), bytes, TensorPrecision::FP32,
          make_contiguous_layout(source.size()), "1", "layer", 1});
      decode(restore);
      check_cuda(cudaMemcpy(actual.data(), gpu_output.get(), bytes, cudaMemcpyDeviceToHost));
      EXPECT_EQ(actual, source);
      restore.selection.tensor_indices = {999};
      EXPECT_THROW(decode(restore), std::invalid_argument);
    }
  shutdown_workspace_pool();
}

class CodecCuda : public tlrc::test::CudaTest, public testing::WithParamInterface<CodecAlgorithm> {};
TEST_P(CodecCuda, ByteBufferRoundTrip) {
  std::vector<std::uint8_t> source(1024), actual(source.size());
  for (std::size_t i = 0; i < source.size(); ++i) source[i] = static_cast<std::uint8_t>(i * 37);
  TestDeviceBuffer input(source.size()), output(source.size());
  check_cuda(cudaMemcpy(input.get(), source.data(), source.size(), cudaMemcpyHostToDevice));
  CodecOptions options;
  options.algorithm = GetParam();
  auto encoded = compress_device_buffer(static_cast<std::uint8_t*>(input.get()), source.size(), options, nullptr);
  try {
    decompress_device_buffer(encoded, static_cast<std::uint8_t*>(output.get()), source.size(), options, nullptr);
    check_cuda(cudaMemcpy(actual.data(), output.get(), actual.size(), cudaMemcpyDeviceToHost));
    EXPECT_EQ(actual, source);
  } catch (...) { free_compressed_buffer(encoded); throw; }
  free_compressed_buffer(encoded);
}
INSTANTIATE_TEST_SUITE_P(AllAlgorithms, CodecCuda, testing::ValuesIn([] {
      std::vector<CodecAlgorithm> algorithms;
      for (const auto& entry : nvcomp_codec::kCodecAlgorithms) algorithms.push_back(entry.second);
      return algorithms;
    }()),
    [](const testing::TestParamInfo<CodecAlgorithm>& info) {
      return codec_algorithm_to_string(info.param);
    });

TEST_P(CodecCuda, RejectsUnalignedPackedInputWithoutPoisoningCuda) {
  CodecOptions options;
  options.algorithm = GetParam();
  const auto alignment = nvcomp_codec::codec_alignments(
      options, nvcomp_codec::CodecOperation::DECOMPRESS);
  EXPECT_GE(alignment.input, 8u);
  EXPECT_EQ(alignment.input % 8, 0u);
  EXPECT_EQ(nvcomp_codec::codec_alignments(
                options, nvcomp_codec::CodecOperation::COMPRESS).output % 8, 0u);
  std::vector<std::uint8_t> source(65536), actual(source.size());
  for (std::size_t i = 0; i < source.size(); ++i) source[i] = 120 + (i * 37 % 7);
  TestDeviceBuffer input(source.size()), output(source.size());
  check_cuda(cudaMemcpy(input.get(), source.data(), source.size(), cudaMemcpyHostToDevice));
  for (auto variant : {BitcompAlgorithm::DEFAULT, BitcompAlgorithm::SPARSE}) {
    if (variant == BitcompAlgorithm::SPARSE && options.algorithm != CodecAlgorithm::BITCOMP) continue;
    options.bitcomp_algorithm = variant;
    auto encoded = compress_device_buffer(static_cast<std::uint8_t*>(input.get()),
                                          source.size(), options, nullptr);
    try {
      TestDeviceBuffer storage(encoded.compressed_bytes + alignment.input);
      auto view = encoded; // The shifted view borrows storage; only encoded owns its allocation.
      view.d_buffer.bytes = encoded.compressed_bytes;
      view.d_buffer.ptr = static_cast<std::uint8_t*>(storage.get()) + 4;
      check_cuda(cudaMemcpy(view.d_buffer.ptr, encoded.d_buffer.ptr, encoded.compressed_bytes,
                            cudaMemcpyDeviceToDevice));
      EXPECT_THROW(decompress_device_buffer(view, static_cast<std::uint8_t*>(output.get()),
                                            source.size(), options, nullptr), std::invalid_argument);
      // The host-side rejection must leave the device usable for a valid decode.
      view.d_buffer.ptr = storage.get();
      check_cuda(cudaMemcpy(view.d_buffer.ptr, encoded.d_buffer.ptr, encoded.compressed_bytes,
                            cudaMemcpyDeviceToDevice));
      decompress_device_buffer(view, static_cast<std::uint8_t*>(output.get()), source.size(),
                               options, nullptr);
      check_cuda(cudaMemcpy(actual.data(), output.get(), actual.size(), cudaMemcpyDeviceToHost));
      EXPECT_EQ(actual, source);
    } catch (...) { free_compressed_buffer(encoded); throw; }
    free_compressed_buffer(encoded);
  }
}

TEST_F(OperationsCuda, SegmentsFileRoundTripAndIncompleteRejection) {
  std::vector<std::uint32_t> source(65, 0x7f800001), actual(65);
  std::vector<std::uint8_t> exp, sm;
  EncodeRequest request;
  request.compression_mode = CompressionMode::BOTH;
  request.output_location = MemoryLocation::HOST;
  request.tensors.push_back({source.data(), source.size() * 4, TensorPrecision::FP32,
      make_contiguous_layout(source.size()), "x", "layer", 0});
  request.destination_allocator = [&](const TlrPackageMeta& meta) {
    exp.resize(meta.exp_payload_bytes); sm.resize(meta.sm_payload_bytes);
    PayloadSegment e, s;
    e.buffer.ptr = exp.data(); e.buffer.bytes = exp.size();
    s.buffer.ptr = sm.data(); s.buffer.bytes = sm.size();
    return PayloadDestinations{{e}, {s}, {}};
  };
  auto encoded = encode(request);
  TlrPackageOwner owner(std::move(encoded.package));
  ASSERT_TRUE(owner->exp_segments.has_value());
  const auto directory = std::filesystem::temp_directory_path() /
      ("tlrc-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() { std::error_code error; std::filesystem::remove_all(path, error); }
  } cleanup{directory};
  const auto path = (directory / "package.tlr").string();
  save_tlr_package_to_file(owner.get(), path);
  PackageLoadOptions options;
  options.target = PackageLoadTarget::HOST_MMAP;
  auto loaded = load_tlr_package_from_file(path, options);
  TlrPackageOwner file_owner(std::move(loaded.package));
  DecodeRequest restore;
  restore.package = file_owner.get();
  restore.outputs.push_back({actual.data(), actual.size() * 4, TensorPrecision::FP32,
      make_contiguous_layout(actual.size()), "x", "layer", 0});
  decode(restore);
  EXPECT_EQ(actual, source);
  owner->discarded_tensor_indices = {0};
  const auto rejected = (directory / "incomplete.tlr").string();
  EXPECT_THROW(save_tlr_package_to_file(owner.get(), rejected), std::invalid_argument);
  EXPECT_FALSE(std::filesystem::exists(rejected));
}
