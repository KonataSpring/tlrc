#include "tlrc/tlrc.h"
#include <gtest/gtest.h>
#include <array>
#include <stdexcept>

using namespace tlrc;

TEST(PublicCpu, DefaultsAndWireDomains) {
  EXPECT_EQ(EncodeRequest{}.compression_mode, CompressionMode::EXP);
  EXPECT_EQ(CodecOptions{}.algorithm, CodecAlgorithm::ANS);
  EXPECT_EQ(CodecOptions{}.chunk_size, 65536u);
  EXPECT_EQ(SchedulerOptions{}.execution_mode, ExecutionMode::MULTI_STREAM);
  EXPECT_EQ(SchedulerOptions{}.workspace_reuse, 1);
  EXPECT_EQ(static_cast<int>(BatchedCodecBackend::LOW_LEVEL), 1);
  EXPECT_EQ(TlrPackageMeta{}.version, 6);
}

TEST(PublicCpu, CodecNamesRoundTripAndRejectUnknown) {
  for (auto algorithm : {CodecAlgorithm::ANS, CodecAlgorithm::BITCOMP,
       CodecAlgorithm::CASCADED, CodecAlgorithm::GDEFLATE, CodecAlgorithm::DEFLATE,
       CodecAlgorithm::LZ4, CodecAlgorithm::SNAPPY, CodecAlgorithm::ZSTD})
    EXPECT_EQ(codec_algorithm_from_string(codec_algorithm_to_string(algorithm)), algorithm);
  EXPECT_THROW(codec_algorithm_from_string("unknown"), std::runtime_error);
  EXPECT_THROW(tensor_precision_from_string("unknown"), std::runtime_error);
}

TEST(PublicCpu, CanonicalMetadataAndContainer) {
  TlrPackageMeta metadata;
  metadata.compression_mode = CompressionMode::NONE;
  auto binary = serialize_tlr_package_meta_binary(metadata);
  const auto restored = deserialize_tlr_package_meta_binary(binary.data(), binary.size());
  EXPECT_EQ(restored.version, 6);
  EXPECT_EQ(restored.compression_mode, CompressionMode::NONE);
  EXPECT_EQ(restored.tensor_count, 0u);
  auto container = serialize_tlr_package_container_prefix(metadata);
  const auto info = inspect_tlr_package_container(container.data(), container.size());
  EXPECT_EQ(info.meta_offset, 64u);
  EXPECT_EQ(tlr_package_container_declared_size(container.data(), container.size()), container.size());
  binary[0] ^= 0xff;
  EXPECT_THROW(deserialize_tlr_package_meta_binary(binary.data(), binary.size()), std::invalid_argument);
  container[0] ^= 0xff;
  EXPECT_THROW(inspect_tlr_package_container(container.data(), container.size()), std::invalid_argument);
  metadata.version = 999;
  EXPECT_THROW(serialize_tlr_package_meta_binary(metadata), std::invalid_argument);
}

TEST(PublicCpu, ScalarAndPackedTailSizes) {
  for (auto precision : {TensorPrecision::FP32, TensorPrecision::BF16, TensorPrecision::FP16,
                        TensorPrecision::FP8_E5M2, TensorPrecision::FP8_E4M3FN}) {
    const auto encoding = split_encoding_for_precision(precision);
    EXPECT_EQ(encoding.exp_bytes(0), 0u);
    EXPECT_EQ(encoding.sm_bytes(0), 0u);
    EXPECT_GT(encoding.exp_bytes(1), 0u);
    EXPECT_GT(encoding.sm_bytes(1), 0u);
    EXPECT_GE(encoding.exp_bytes(65), encoding.exp_bytes(64));
    EXPECT_GE(encoding.sm_bytes(65), encoding.sm_bytes(64));
  }
}

TEST(PublicCpu, Int8IsAStoragePrecisionWithoutSplitFields) {
  EXPECT_EQ(static_cast<int>(TensorPrecision::INT8), 5);
  EXPECT_EQ(storage_element_size(TensorPrecision::INT8), 1u);
  EXPECT_EQ(tensor_precision_from_string("int8"), TensorPrecision::INT8);
  EXPECT_EQ(tensor_precision_to_string(TensorPrecision::INT8), "int8");
  EXPECT_THROW(split_encoding_for_precision(TensorPrecision::INT8), std::invalid_argument);
}
