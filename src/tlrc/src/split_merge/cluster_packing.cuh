#pragma once

#include "split_merge/vectorized_io.cuh"

namespace tlrc::split_merge {

template <typename Storage, int ExponentBits, int MantissaBits, int ClusterElements,
          int ElementsPerThread>
struct ClusterFormat {
  using StorageType = Storage;
  static constexpr int kExponentBits = ExponentBits;
  static constexpr int kMantissaBits = MantissaBits;
  static constexpr int kSmBits = MantissaBits + 1;
  static constexpr int kClusterElements = ClusterElements;
  static constexpr int kWidth = ElementsPerThread;
  static constexpr int kExpBytes = kWidth * kExponentBits / 8;
  static constexpr int kSmBytes = kWidth * kSmBits / 8;
  static_assert(ExponentBits + MantissaBits + 1 == sizeof(Storage) * 8);
  static_assert(kWidth % kClusterElements == 0);
  static_assert(kClusterElements * kExponentBits % 8 == 0);
  static_assert(kClusterElements * kSmBits % 8 == 0);
};

using Fp16Cluster = ClusterFormat<std::uint16_t, 5, 10, 8, 8>;
using Fp8E5M2Cluster = ClusterFormat<std::uint8_t, 5, 2, 8, 8>;
using Fp8E4M3FNCluster = ClusterFormat<std::uint8_t, 4, 3, 2, 16>;

template <int Bits>
__device__ __forceinline__ void put_cluster_field(
    std::uint8_t* bytes, int lane, std::uint32_t value) {
  const int byte = lane * Bits / 8;
  const int shift = lane * Bits % 8;
  const std::uint32_t word = value << shift;
#pragma unroll
  for (int j = 0; j < (Bits + shift + 7) / 8; ++j) {
    bytes[byte + j] |= static_cast<std::uint8_t>(word >> (8 * j));
  }
}

template <int Bits>
__device__ __forceinline__ std::uint32_t get_cluster_field(
    const std::uint8_t* bytes, int lane) {
  const int byte = lane * Bits / 8;
  const int shift = lane * Bits % 8;
  std::uint32_t word = 0;
#pragma unroll
  for (int j = 0; j < (Bits + shift + 7) / 8; ++j) {
    word |= static_cast<std::uint32_t>(bytes[byte + j]) << (8 * j);
  }
  return (word >> shift) & ((1u << Bits) - 1u);
}

template <int Bytes>
__device__ __forceinline__ void read_cluster_bytes(
    const std::uint8_t* src, std::uint8_t* dst, int count) {
  if constexpr (Bytes == 8) {
    if (count == 8 && reinterpret_cast<std::uintptr_t>(src) % 8 == 0) {
      const auto words = load_u64_aligned(src);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        dst[i] = static_cast<std::uint8_t>(words.x >> (i * 8));
        dst[i + 4] = static_cast<std::uint8_t>(words.y >> (i * 8));
      }
      return;
    }
  }
#pragma unroll
  for (int i = 0; i < Bytes; ++i) {
    if (i < count) dst[i] = src[i];
  }
}

template <int Bytes>
__device__ __forceinline__ void write_cluster_bytes(
    std::uint8_t* dst, const std::uint8_t* src, int count) {
  if constexpr (Bytes == 8) {
    if (count == 8 && reinterpret_cast<std::uintptr_t>(dst) % 8 == 0) {
      std::uint32_t lo = 0, hi = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        lo |= static_cast<std::uint32_t>(src[i]) << (i * 8);
        hi |= static_cast<std::uint32_t>(src[i + 4]) << (i * 8);
      }
      store_u64_aligned(dst, make_uint2(lo, hi));
      return;
    }
  }
#pragma unroll
  for (int i = 0; i < Bytes; ++i) {
    if (i < count) dst[i] = src[i];
  }
}

// Each invocation owns complete, byte-aligned clusters. Tail padding is zeroed
// in registers, never by a shared-byte read/modify/write on global memory.
template <typename Format, typename Index>
__device__ __forceinline__ void split_cluster(
    const typename Format::StorageType* input, const Index& index,
    bool contiguous, std::int64_t start, int count,
    std::uint8_t* exp, std::uint8_t* sm) {
  using Storage = typename Format::StorageType;
  constexpr int width = Format::kWidth;
  Storage values[width]{};
  bool loaded = false;
  if (contiguous && count == width) {
    const auto* ptr = input + index.offset(start);
    if constexpr (sizeof(Storage) * width == 16) {
      if (reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0) {
        const auto v = load_u128_aligned(ptr);
        const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < width; ++i) {
          values[i] = static_cast<Storage>(
              words[i / (4 / sizeof(Storage))] >>
              ((i % (4 / sizeof(Storage))) * sizeof(Storage) * 8));
        }
        loaded = true;
      }
    } else if constexpr (sizeof(Storage) * width == 8) {
      if (reinterpret_cast<std::uintptr_t>(ptr) % 8 == 0) {
        const auto v = load_u64_aligned(ptr);
        const std::uint32_t words[2] = {v.x, v.y};
#pragma unroll
        for (int i = 0; i < width; ++i) {
          values[i] = static_cast<Storage>(words[i / 4] >> ((i % 4) * 8));
        }
        loaded = true;
      }
    }
  }
  if (!loaded) {
#pragma unroll
    for (int i = 0; i < width; ++i) {
      if (i < count) values[i] = input[index.offset(start + i)];
    }
  }
  std::uint8_t exp_bytes[Format::kExpBytes]{};
  std::uint8_t sm_bytes[Format::kSmBytes]{};
#pragma unroll
  for (int i = 0; i < width; ++i) {
    if (i < count) {
      const std::uint32_t bits = values[i];
      put_cluster_field<Format::kExponentBits>(exp_bytes, i,
          (bits >> Format::kMantissaBits) & ((1u << Format::kExponentBits) - 1u));
      put_cluster_field<Format::kSmBits>(sm_bytes, i,
          ((bits >> (sizeof(Storage) * 8 - 1)) << Format::kMantissaBits) |
          (bits & ((1u << Format::kMantissaBits) - 1u)));
    }
  }
  // Divide before multiplying: start is a multiple of the execution width.
  write_cluster_bytes<Format::kExpBytes>(
      exp + static_cast<std::size_t>(start / width) * Format::kExpBytes, exp_bytes,
      (count * Format::kExponentBits + 7) / 8);
  write_cluster_bytes<Format::kSmBytes>(
      sm + static_cast<std::size_t>(start / width) * Format::kSmBytes, sm_bytes,
      (count * Format::kSmBits + 7) / 8);
}

template <typename Format, typename Index>
__device__ __forceinline__ void merge_cluster(
    const std::uint8_t* exp, const std::uint8_t* sm,
    typename Format::StorageType* output, const Index& index,
    bool contiguous, std::int64_t start, int count) {
  using Storage = typename Format::StorageType;
  constexpr int width = Format::kWidth;
  const auto* exp_src = exp + static_cast<std::size_t>(start / width) * Format::kExpBytes;
  const auto* sm_src = sm + static_cast<std::size_t>(start / width) * Format::kSmBytes;
  std::uint8_t exp_bytes[Format::kExpBytes]{};
  std::uint8_t sm_bytes[Format::kSmBytes]{};
  read_cluster_bytes<Format::kExpBytes>(
      exp_src, exp_bytes, (count * Format::kExponentBits + 7) / 8);
  read_cluster_bytes<Format::kSmBytes>(
      sm_src, sm_bytes, (count * Format::kSmBits + 7) / 8);
  Storage values[width]{};
#pragma unroll
  for (int i = 0; i < width; ++i) {
    if (i < count) {
      const auto e = get_cluster_field<Format::kExponentBits>(exp_bytes, i);
      const auto s = get_cluster_field<Format::kSmBits>(sm_bytes, i);
      values[i] = static_cast<Storage>(
          ((s >> Format::kMantissaBits) << (sizeof(Storage) * 8 - 1)) |
          (e << Format::kMantissaBits) |
          (s & ((1u << Format::kMantissaBits) - 1u)));
    }
  }
  if (contiguous && count == width) {
    auto* ptr = output + index.offset(start);
    constexpr int bytes = sizeof(Storage) * width;
    if (reinterpret_cast<std::uintptr_t>(ptr) % bytes == 0) {
      std::uint32_t words[bytes / 4]{};
#pragma unroll
      for (int i = 0; i < width; ++i) {
        words[i / (4 / sizeof(Storage))] |= static_cast<std::uint32_t>(values[i]) <<
            ((i % (4 / sizeof(Storage))) * sizeof(Storage) * 8);
      }
      if constexpr (bytes == 16) {
        store_u128_aligned(ptr, make_uint4(words[0], words[1], words[2], words[3]));
      } else {
        static_assert(bytes == 8);
        store_u64_aligned(ptr, make_uint2(words[0], words[1]));
      }
      return;
    }
  }
#pragma unroll
  for (int i = 0; i < width; ++i) {
    if (i < count) output[index.offset(start + i)] = values[i];
  }
}

} // namespace tlrc::split_merge
