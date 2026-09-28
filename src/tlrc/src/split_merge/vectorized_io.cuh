#pragma once

#include <cuda_runtime.h>
#include "tlrc/split_merge.h"

#include <cstddef>
#include <cstdint>

namespace tlrc::split_merge {

constexpr int kBf16VectorWidth = 8;
constexpr int kFp32VectorWidth = 4;

static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16);
static_assert(sizeof(uint2) == 8 && alignof(uint2) == 8);

// Keep each aligned access at its explicit width under every optimization level.
// Callers must pass naturally aligned addresses, as checked inside each
// thread's full-group branch using the effective tensor and field addresses.
__device__ __forceinline__ uint4 load_u128_aligned(const void* ptr) {
  uint4 value;
  asm volatile(
      "ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
      : "l"(ptr)
      : "memory");
  return value;
}

__device__ __forceinline__ void store_u128_aligned(
    void* ptr,
    uint4 value) {
  asm volatile(
      "st.global.v4.u32 [%0], {%1, %2, %3, %4};"
      :
      : "l"(ptr),
        "r"(value.x),
        "r"(value.y),
        "r"(value.z),
        "r"(value.w)
      : "memory");
}

__device__ __forceinline__ uint2 load_u64_aligned(const void* ptr) {
  uint2 value;
  asm volatile(
      "ld.global.v2.u32 {%0, %1}, [%2];"
      : "=r"(value.x), "=r"(value.y)
      : "l"(ptr)
      : "memory");
  return value;
}

__device__ __forceinline__ void store_u64_aligned(
    void* ptr,
    uint2 value) {
  asm volatile(
      "st.global.v2.u32 [%0], {%1, %2};"
      :
      : "l"(ptr), "r"(value.x), "r"(value.y)
      : "memory");
}

__device__ __forceinline__ bool is_aligned_for(const void* ptr, std::size_t alignment) {
  return reinterpret_cast<std::uintptr_t>(ptr) % alignment == 0;
}

__device__ __forceinline__ bool can_vectorize_bf16_split(
    const void* effective_input,
    const void* exp_output,
    const void* sm_output) {
  return is_aligned_for(effective_input, alignof(uint4)) &&
         is_aligned_for(exp_output, alignof(uint2)) &&
         is_aligned_for(sm_output, alignof(uint2));
}

__device__ __forceinline__ bool can_vectorize_bf16_merge(
    const void* exp_input,
    const void* sm_input,
    const void* effective_output) {
  return is_aligned_for(exp_input, alignof(uint2)) &&
         is_aligned_for(sm_input, alignof(uint2)) &&
         is_aligned_for(effective_output, alignof(uint4));
}

__device__ __forceinline__ bool can_vectorize_fp32_split(
    const void* effective_input,
    const void* exp_output,
    const void* sm_output) {
  return is_aligned_for(effective_input, alignof(uint4)) &&
         is_aligned_for(exp_output, alignof(std::uint32_t)) &&
         is_aligned_for(sm_output, alignof(std::uint32_t));
}

__device__ __forceinline__ bool can_vectorize_fp32_merge(
    const void* exp_input,
    const void* sm_input,
    const void* effective_output) {
  return is_aligned_for(exp_input, alignof(std::uint32_t)) &&
         is_aligned_for(sm_input, alignof(std::uint32_t)) &&
         is_aligned_for(effective_output, alignof(uint4));
}

// Every complete field group advances by Bytes. The access width must divide
// that stride, so all lanes in a regular warp use the same width. Odd fields
// use byte I/O without a per-lane alignment ladder.
template <int Bytes, int WordBytes>
__device__ __forceinline__ void read_word_blocks(const std::uint8_t* src, std::uint32_t* words) {
  static_assert(Bytes % WordBytes == 0);
#pragma unroll
  for (int offset = 0; offset < Bytes; offset += WordBytes) {
    if constexpr (WordBytes == 16) {
      const auto v = load_u128_aligned(src + offset);
      words[offset / 4] = v.x; words[offset / 4 + 1] = v.y;
      words[offset / 4 + 2] = v.z; words[offset / 4 + 3] = v.w;
    } else if constexpr (WordBytes == 8) {
      const auto v = load_u64_aligned(src + offset);
      words[offset / 4] = v.x; words[offset / 4 + 1] = v.y;
    } else if constexpr (WordBytes == 4) {
      words[offset / 4] = *reinterpret_cast<const std::uint32_t*>(src + offset);
    } else if constexpr (WordBytes == 2) {
      words[offset / 4] |= std::uint32_t(*reinterpret_cast<const std::uint16_t*>(src + offset)) << (offset % 4 * 8);
    } else {
      words[offset / 4] |= std::uint32_t(src[offset]) << (offset % 4 * 8);
    }
  }
}

template <int Bytes, int WordBytes>
__device__ __forceinline__ void write_word_blocks(std::uint8_t* dst, const std::uint32_t* words) {
  static_assert(Bytes % WordBytes == 0);
#pragma unroll
  for (int offset = 0; offset < Bytes; offset += WordBytes) {
    if constexpr (WordBytes == 16) {
      store_u128_aligned(dst + offset, make_uint4(words[offset / 4], words[offset / 4 + 1],
                                                words[offset / 4 + 2], words[offset / 4 + 3]));
    } else if constexpr (WordBytes == 8) {
      store_u64_aligned(dst + offset, make_uint2(words[offset / 4], words[offset / 4 + 1]));
    } else if constexpr (WordBytes == 4) {
      *reinterpret_cast<std::uint32_t*>(dst + offset) = words[offset / 4];
    } else if constexpr (WordBytes == 2) {
      *reinterpret_cast<std::uint16_t*>(dst + offset) = words[offset / 4] >> (offset % 4 * 8);
    } else {
      dst[offset] = words[offset / 4] >> (offset % 4 * 8);
    }
  }
}

template <int Bytes>
__device__ __forceinline__ void read_exact_words(
    const std::uint8_t* src, std::uint32_t* words, std::uintptr_t stride_mask = 0) {
  const auto mask = reinterpret_cast<std::uintptr_t>(src) | stride_mask;
  if constexpr (Bytes % 16 == 0) {
    if ((mask & 15) == 0) { read_word_blocks<Bytes, 16>(src, words); return; }
  }
  if constexpr (Bytes % 8 == 0) {
    if ((mask & 7) == 0) { read_word_blocks<Bytes, 8>(src, words); return; }
  }
  if constexpr (Bytes % 4 == 0) {
    if ((mask & 3) == 0) { read_word_blocks<Bytes, 4>(src, words); return; }
  }
  if constexpr (Bytes % 2 == 0) {
    if ((mask & 1) == 0) { read_word_blocks<Bytes, 2>(src, words); return; }
  }
  read_word_blocks<Bytes, 1>(src, words);
}

template <int Bytes>
__device__ __forceinline__ void write_exact_words(
    std::uint8_t* dst, const std::uint32_t* words, std::uintptr_t stride_mask = 0) {
  const auto mask = reinterpret_cast<std::uintptr_t>(dst) | stride_mask;
  if constexpr (Bytes % 16 == 0) {
    if ((mask & 15) == 0) { write_word_blocks<Bytes, 16>(dst, words); return; }
  }
  if constexpr (Bytes % 8 == 0) {
    if ((mask & 7) == 0) { write_word_blocks<Bytes, 8>(dst, words); return; }
  }
  if constexpr (Bytes % 4 == 0) {
    if ((mask & 3) == 0) { write_word_blocks<Bytes, 4>(dst, words); return; }
  }
  if constexpr (Bytes % 2 == 0) {
    if ((mask & 1) == 0) { write_word_blocks<Bytes, 2>(dst, words); return; }
  }
  write_word_blocks<Bytes, 1>(dst, words);
}

struct LayoutAccess {
  std::int64_t inner_run = 1;
  std::uint32_t alignment_elements = 0;
};

inline LayoutAccess describe_layout_access(const TensorLayout& layout) {
  LayoutAccess access;
  if (layout.is_contiguous) return access;
  int axis = layout.rank - 1;
  for (; axis >= 0; --axis) {
    if (layout.sizes[axis] == 1) continue;
    if (layout.strides[axis] != access.inner_run || layout.sizes[axis] == 0) break;
    access.inner_run *= layout.sizes[axis]; // Validated logical extent bounds this product.
  }
  // Only low bits matter for accesses no wider than 16 bytes. Including the
  // inner-run length handles groups whose logical start shifts between rows.
  access.alignment_elements = static_cast<std::uint32_t>(access.inner_run & 15);
  for (; axis >= 0; --axis) {
    if (layout.sizes[axis] > 1)
      access.alignment_elements |= static_cast<std::uint32_t>(layout.strides[axis] & 15);
  }
  return access;
}

struct Bf16SplitPack8 {
  uint2 exp;
  uint2 sm;
};

__device__ __forceinline__ Bf16SplitPack8 split_bf16_pack8(uint4 input) {
  const std::uint32_t input_words[4] = {
      input.x, input.y, input.z, input.w};
  std::uint32_t exp_words[2] = {0, 0};
  std::uint32_t sm_words[2] = {0, 0};
#pragma unroll
  for (int i = 0; i < kBf16VectorWidth; ++i) {
    const std::uint16_t bits = static_cast<std::uint16_t>(
        input_words[i / 2] >> ((i % 2) * 16));
    const std::uint32_t shift = static_cast<std::uint32_t>((i % 4) * 8);
    exp_words[i / 4] |=
        static_cast<std::uint32_t>((bits >> 7) & 0xFFu) << shift;
    sm_words[i / 4] |=
        static_cast<std::uint32_t>(
            (((bits >> 15) & 0x1u) << 7) | (bits & 0x7Fu))
        << shift;
  }
  Bf16SplitPack8 result{};
  result.exp = make_uint2(exp_words[0], exp_words[1]);
  result.sm = make_uint2(sm_words[0], sm_words[1]);
  return result;
}

__device__ __forceinline__ uint4 merge_bf16_pack8(uint2 exp, uint2 sm) {
  const std::uint32_t exp_words[2] = {exp.x, exp.y};
  const std::uint32_t sm_words[2] = {sm.x, sm.y};
  std::uint32_t output_words[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < kBf16VectorWidth; ++i) {
    const std::uint32_t shift = static_cast<std::uint32_t>((i % 4) * 8);
    const std::uint8_t exp_byte =
        static_cast<std::uint8_t>(exp_words[i / 4] >> shift);
    const std::uint8_t sm_byte =
        static_cast<std::uint8_t>(sm_words[i / 4] >> shift);
    const std::uint16_t bits = static_cast<std::uint16_t>(
        (static_cast<std::uint16_t>((sm_byte >> 7) & 0x1u) << 15) |
        (static_cast<std::uint16_t>(exp_byte) << 7) |
        static_cast<std::uint16_t>(sm_byte & 0x7Fu));
    output_words[i / 2] |=
        static_cast<std::uint32_t>(bits) << ((i % 2) * 16);
  }
  return make_uint4(
      output_words[0],
      output_words[1],
      output_words[2],
      output_words[3]);
}

struct Fp32SplitPack4 {
  std::uint32_t exp;
  std::uint32_t sm0;
  std::uint32_t sm1;
  std::uint32_t sm2;
};

__device__ __forceinline__ Fp32SplitPack4 split_fp32_pack4(uint4 input) {
  const std::uint32_t bits[4] = {input.x, input.y, input.z, input.w};
  std::uint32_t exp_word = 0;
  std::uint32_t sm[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < kFp32VectorWidth; ++i) {
    exp_word |= ((bits[i] >> 23) & 0xFFu) << (i * 8);
    sm[i] = (((bits[i] >> 31) & 0x1u) << 23) |
            (bits[i] & 0x7FFFFFu);
  }
  Fp32SplitPack4 result{};
  result.exp = exp_word;
  result.sm0 = sm[0] | ((sm[1] & 0xFFu) << 24);
  result.sm1 = (sm[1] >> 8) | ((sm[2] & 0xFFFFu) << 16);
  result.sm2 = (sm[2] >> 16) | (sm[3] << 8);
  return result;
}

__device__ __forceinline__ uint4 merge_fp32_pack4(
    std::uint32_t exp_word,
    std::uint32_t sm0_word,
    std::uint32_t sm1_word,
    std::uint32_t sm2_word) {
  const std::uint32_t sm[4] = {
      sm0_word & 0xFFFFFFu,
      (sm0_word >> 24) | ((sm1_word & 0xFFFFu) << 8),
      (sm1_word >> 16) | ((sm2_word & 0xFFu) << 16),
      sm2_word >> 8};
  std::uint32_t bits[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < kFp32VectorWidth; ++i) {
    const std::uint32_t sign = (sm[i] >> 23) & 0x1u;
    const std::uint32_t mantissa = sm[i] & 0x7FFFFFu;
    const std::uint32_t exponent = (exp_word >> (i * 8)) & 0xFFu;
    bits[i] = (sign << 31) | (exponent << 23) | mantissa;
  }
  return make_uint4(bits[0], bits[1], bits[2], bits[3]);
}

} // namespace tlrc::split_merge
