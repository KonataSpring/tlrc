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

using Bf16Cluster = ClusterFormat<std::uint16_t, 8, 7, 1, kBf16VectorWidth>;
using Fp32Cluster = ClusterFormat<std::uint32_t, 8, 23, 1, kFp32VectorWidth>;
using Fp16Cluster = ClusterFormat<std::uint16_t, 5, 10, 8, 8>;
using Fp8E5M2Cluster = ClusterFormat<std::uint8_t, 5, 2, 8, 8>;
using Fp8E4M3FNCluster = ClusterFormat<std::uint8_t, 4, 3, 2, 16>;

// One thread owns these words. Unrolled callers keep word indices constant;
// fields cross register boundaries without a byte-array expansion.
template <int Bits, int Elements>
struct ClusterField {
  static_assert(Bits > 0 && Bits < 32 && Bits * Elements % 8 == 0);
  static constexpr int kBytes = Bits * Elements / 8;
  std::uint32_t words[(kBytes + 3) / 4]{};

  __device__ __forceinline__ void put(int lane, std::uint32_t value) {
    const int word = lane * Bits / 32;
    const int shift = lane * Bits % 32;
    words[word] |= value << shift;
    if (shift + Bits > 32) words[word + 1] |= value >> (32 - shift);
  }

  __device__ __forceinline__ std::uint32_t get(int lane) const {
    const int word = lane * Bits / 32;
    const int shift = lane * Bits % 32;
    std::uint32_t value = words[word] >> shift;
    if (shift + Bits > 32) value |= words[word + 1] << (32 - shift);
    return value & ((1u << Bits) - 1u);
  }

  // Read once into zero-initialized words. Odd-sized fields and partial bytes
  // use exact byte accesses, without reading outside the canonical field.
  __device__ __forceinline__ void read(const std::uint8_t* src, int bytes, std::uintptr_t stride_mask = 0) {
    if (bytes == kBytes) {
      read_exact_words<kBytes>(src, words, stride_mask);
      return;
    }
#pragma unroll
    for (int i = 0; i < kBytes; ++i) {
      if (i < bytes) words[i / 4] |= static_cast<std::uint32_t>(src[i]) << (i % 4 * 8);
    }
  }

  __device__ __forceinline__ void write(std::uint8_t* dst, int bytes, std::uintptr_t stride_mask = 0) const {
    if (bytes == kBytes) {
      write_exact_words<kBytes>(dst, words, stride_mask);
      return;
    }
#pragma unroll
    for (int i = 0; i < kBytes; ++i) {
      if (i < bytes) dst[i] = static_cast<std::uint8_t>(words[i / 4] >> (i % 4 * 8));
    }
  }
};

template <typename Format>
struct ClusterFields {
  using Storage = typename Format::StorageType;
  ClusterField<Format::kExponentBits, Format::kWidth> exp;
  ClusterField<Format::kSmBits, Format::kWidth> sm;

  __device__ __forceinline__ void put(int lane, std::uint32_t bits) {
    exp.put(lane, (bits >> Format::kMantissaBits) & ((1u << Format::kExponentBits) - 1u));
    sm.put(lane, ((bits >> (sizeof(Storage) * 8 - 1)) << Format::kMantissaBits) |
        (bits & ((1u << Format::kMantissaBits) - 1u)));
  }

  __device__ __forceinline__ Storage get(int lane) const {
    const auto e = exp.get(lane);
    const auto s = sm.get(lane);
    return static_cast<Storage>(
        ((s >> Format::kMantissaBits) << (sizeof(Storage) * 8 - 1)) |
        (e << Format::kMantissaBits) | (s & ((1u << Format::kMantissaBits) - 1u)));
  }
};

// Byte-aligned fields retain their specialized pack8/pack4 arithmetic. Both
// launch forms use these helpers for vector access and bounded scalar fallback.
template <typename Format, typename Index>
__device__ __forceinline__ void split_byte_aligned_cluster(
    const typename Format::StorageType* input, const Index& index,
    bool contiguous, std::int64_t start, int count,
    std::uint8_t* exp, std::uint8_t* sm) {
  using Storage = typename Format::StorageType;
  static_assert(Format::kExponentBits == 8);
  static_assert((Format::kSmBits == 8 && Format::kWidth == kBf16VectorWidth) ||
                (Format::kSmBits == 24 && Format::kWidth == kFp32VectorWidth));
  constexpr int sm_bytes = Format::kSmBits / 8;
  auto* exp_dst = exp + static_cast<std::size_t>(start);
  auto* sm_dst = sm + static_cast<std::size_t>(start) * sm_bytes;
  if (contiguous && count == Format::kWidth &&
      (index.alignment_elements * sizeof(Storage)) % 16 == 0) {
    const auto* ptr = input + index.offset(start);
    if constexpr (Format::kSmBits == 8) {
      if (can_vectorize_bf16_split(ptr, exp_dst, sm_dst)) {
        const auto result = split_bf16_pack8(load_u128_aligned(ptr));
        store_u64_aligned(exp_dst, result.exp);
        store_u64_aligned(sm_dst, result.sm);
        return;
      }
    } else {
      if (can_vectorize_fp32_split(ptr, exp_dst, sm_dst)) {
        const auto result = split_fp32_pack4(load_u128_aligned(ptr));
        *reinterpret_cast<std::uint32_t*>(exp_dst) = result.exp;
        auto* sm_words = reinterpret_cast<std::uint32_t*>(sm_dst);
        sm_words[0] = result.sm0;
        sm_words[1] = result.sm1;
        sm_words[2] = result.sm2;
        return;
      }
    }
  }
  if (count == Format::kWidth) {
    std::uint32_t raw[4]{};
    if (contiguous) {
      read_exact_words<16>(reinterpret_cast<const std::uint8_t*>(input + index.offset(start)), raw, index.alignment_elements * sizeof(Storage));
    } else {
#pragma unroll
      for (int i = 0; i < Format::kWidth; ++i) {
        raw[i / (4 / sizeof(Storage))] |= std::uint32_t(input[index.offset(start + i)]) <<
            (i % (4 / sizeof(Storage)) * sizeof(Storage) * 8);
      }
    }
    const auto value = make_uint4(raw[0], raw[1], raw[2], raw[3]);
    if constexpr (Format::kSmBits == 8) {
      const auto fields = split_bf16_pack8(value);
      const std::uint32_t e[2] = {fields.exp.x, fields.exp.y};
      const std::uint32_t r[2] = {fields.sm.x, fields.sm.y};
      write_exact_words<8>(exp_dst, e); write_exact_words<8>(sm_dst, r);
    } else {
      const auto fields = split_fp32_pack4(value);
      const std::uint32_t e[1] = {fields.exp};
      const std::uint32_t r[3] = {fields.sm0, fields.sm1, fields.sm2};
      write_exact_words<4>(exp_dst, e); write_exact_words<12>(sm_dst, r);
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < Format::kWidth; ++i) {
    if (i < count) {
      const std::uint32_t bits = __ldg(input + index.offset(start + i));
      exp_dst[i] = static_cast<std::uint8_t>((bits >> Format::kMantissaBits) & 0xffu);
      const std::uint32_t residual =
          ((bits >> (sizeof(Storage) * 8 - 1)) << Format::kMantissaBits) |
          (bits & ((1u << Format::kMantissaBits) - 1u));
#pragma unroll
      for (int b = 0; b < sm_bytes; ++b) {
        sm_dst[i * sm_bytes + b] = static_cast<std::uint8_t>(residual >> (b * 8));
      }
    }
  }
}

template <typename Format, typename Index>
__device__ __forceinline__ void merge_byte_aligned_cluster(
    const std::uint8_t* exp, const std::uint8_t* sm,
    typename Format::StorageType* output, const Index& index,
    bool contiguous, std::int64_t start, int count) {
  using Storage = typename Format::StorageType;
  static_assert(Format::kExponentBits == 8);
  static_assert((Format::kSmBits == 8 && Format::kWidth == kBf16VectorWidth) ||
                (Format::kSmBits == 24 && Format::kWidth == kFp32VectorWidth));
  constexpr int sm_bytes = Format::kSmBits / 8;
  const auto* exp_src = exp + static_cast<std::size_t>(start);
  const auto* sm_src = sm + static_cast<std::size_t>(start) * sm_bytes;
  if (contiguous && count == Format::kWidth &&
      (index.alignment_elements * sizeof(Storage)) % 16 == 0) {
    auto* ptr = output + index.offset(start);
    if constexpr (Format::kSmBits == 8) {
      if (can_vectorize_bf16_merge(exp_src, sm_src, ptr)) {
        store_u128_aligned(ptr, merge_bf16_pack8(
            load_u64_aligned(exp_src), load_u64_aligned(sm_src)));
        return;
      }
    } else {
      if (can_vectorize_fp32_merge(exp_src, sm_src, ptr)) {
        const auto exponent = *reinterpret_cast<const std::uint32_t*>(exp_src);
        const auto* sm_words = reinterpret_cast<const std::uint32_t*>(sm_src);
        store_u128_aligned(ptr, merge_fp32_pack4(
            exponent, sm_words[0], sm_words[1], sm_words[2]));
        return;
      }
    }
  }
  if (count == Format::kWidth) {
    std::uint32_t e[(Format::kExpBytes + 3) / 4]{};
    std::uint32_t r[(Format::kSmBytes + 3) / 4]{};
    read_exact_words<Format::kExpBytes>(exp_src, e);
    read_exact_words<Format::kSmBytes>(sm_src, r);
    uint4 value;
    if constexpr (Format::kSmBits == 8) {
      value = merge_bf16_pack8(make_uint2(e[0], e[1]), make_uint2(r[0], r[1]));
    } else {
      value = merge_fp32_pack4(e[0], r[0], r[1], r[2]);
    }
    const std::uint32_t raw[4] = {value.x, value.y, value.z, value.w};
    if (contiguous) {
      write_exact_words<16>(reinterpret_cast<std::uint8_t*>(output + index.offset(start)), raw, index.alignment_elements * sizeof(Storage));
    } else {
#pragma unroll
      for (int i = 0; i < Format::kWidth; ++i) {
        output[index.offset(start + i)] = static_cast<Storage>(raw[i / (4 / sizeof(Storage))] >>
            (i % (4 / sizeof(Storage)) * sizeof(Storage) * 8));
      }
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < Format::kWidth; ++i) {
    if (i < count) {
      const std::uint32_t exponent = __ldg(exp_src + i);
      std::uint32_t residual = 0;
#pragma unroll
      for (int b = 0; b < sm_bytes; ++b) {
        residual |= static_cast<std::uint32_t>(__ldg(sm_src + i * sm_bytes + b)) << (b * 8);
      }
      output[index.offset(start + i)] = static_cast<Storage>(
          ((residual >> Format::kMantissaBits) << (sizeof(Storage) * 8 - 1)) |
          (exponent << Format::kMantissaBits) |
          (residual & ((1u << Format::kMantissaBits) - 1u)));
    }
  }
}

// Each invocation owns complete, byte-aligned storage clusters. Zero-initialized
// registers supply tail padding; no shared-byte global read/modify/write is used.
template <typename Format, typename Index>
__device__ __forceinline__ void split_cluster(
    const typename Format::StorageType* input, const Index& index,
    bool contiguous, std::int64_t start, int count,
    std::uint8_t* exp, std::uint8_t* sm) {
  if constexpr (Format::kExponentBits % 8 == 0 && Format::kSmBits % 8 == 0) {
    split_byte_aligned_cluster<Format>(input, index, contiguous, start, count, exp, sm);
  } else {
    using Storage = typename Format::StorageType;
    constexpr int width = Format::kWidth;
    constexpr int raw_bytes = sizeof(Storage) * width;
    static_assert(raw_bytes == 8 || raw_bytes == 16);
    ClusterFields<Format> fields;
    // Divide before multiplying: start is a multiple of the execution width.
    auto* exp_dst = exp + static_cast<std::size_t>(start / width) * Format::kExpBytes;
    auto* sm_dst = sm + static_cast<std::size_t>(start / width) * Format::kSmBytes;
    const auto* ptr = input + index.offset(start);
    if (contiguous && count == width &&
        ((reinterpret_cast<std::uintptr_t>(ptr) |
          (index.alignment_elements * sizeof(Storage))) % (sizeof(Storage) * 2) == 0)) {
      ClusterField<sizeof(Storage) * 8, width> raw;
      raw.read(reinterpret_cast<const std::uint8_t*>(ptr), raw_bytes,
          index.alignment_elements * sizeof(Storage));
#pragma unroll
      for (int i = 0; i < width; ++i) fields.put(i, raw.get(i));
      // Keep complete-field stores in the full-group branch so their byte counts
      // stay constant through code generation instead of retaining tail predicates.
      fields.exp.write(exp_dst, Format::kExpBytes);
      fields.sm.write(sm_dst, Format::kSmBytes);
      return;
    }
#pragma unroll
    for (int i = 0; i < width; ++i) {
      if (i < count) fields.put(i, contiguous ? ptr[i] : input[index.offset(start + i)]);
    }
    fields.exp.write(exp_dst, (count * Format::kExponentBits + 7) / 8);
    fields.sm.write(sm_dst, (count * Format::kSmBits + 7) / 8);
  }
}

template <typename Format, typename Index>
__device__ __forceinline__ void merge_cluster(
    const std::uint8_t* exp, const std::uint8_t* sm,
    typename Format::StorageType* output, const Index& index,
    bool contiguous, std::int64_t start, int count) {
  if constexpr (Format::kExponentBits % 8 == 0 && Format::kSmBits % 8 == 0) {
    merge_byte_aligned_cluster<Format>(exp, sm, output, index, contiguous, start, count);
  } else {
    using Storage = typename Format::StorageType;
    constexpr int width = Format::kWidth;
    constexpr int raw_bytes = sizeof(Storage) * width;
    static_assert(raw_bytes == 8 || raw_bytes == 16);
    ClusterFields<Format> fields;
    fields.exp.read(exp + static_cast<std::size_t>(start / width) * Format::kExpBytes,
        (count * Format::kExponentBits + 7) / 8);
    fields.sm.read(sm + static_cast<std::size_t>(start / width) * Format::kSmBytes,
        (count * Format::kSmBits + 7) / 8);
    auto* ptr = output + index.offset(start);
    if (contiguous && count == width &&
        ((reinterpret_cast<std::uintptr_t>(ptr) |
          (index.alignment_elements * sizeof(Storage))) % (sizeof(Storage) * 2) == 0)) {
      ClusterField<sizeof(Storage) * 8, width> raw;
#pragma unroll
      for (int i = 0; i < width; ++i) raw.put(i, fields.get(i));
      raw.write(reinterpret_cast<std::uint8_t*>(ptr), raw_bytes,
          index.alignment_elements * sizeof(Storage));
    } else {
#pragma unroll
      for (int i = 0; i < width; ++i) {
        if (i < count) {
          if (contiguous) ptr[i] = fields.get(i);
          else output[index.offset(start + i)] = fields.get(i);
        }
      }
    }
  }
}

} // namespace tlrc::split_merge
