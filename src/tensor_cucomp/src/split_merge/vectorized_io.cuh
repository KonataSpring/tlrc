#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tensor_cucomp::split_merge {

constexpr int kBf16VectorWidth = 8;
constexpr int kFp16VectorWidth = 8;
constexpr int kFp32VectorWidth = 4;

static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16);
static_assert(sizeof(uint2) == 8 && alignof(uint2) == 8);

// Keep each aligned access at its explicit width under every optimization level.
// Callers must pass naturally aligned addresses, as enforced by the host gates
// below and by pack-aligned tile starts.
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

inline bool is_aligned_for(const void* ptr, std::size_t alignment) {
  return reinterpret_cast<std::uintptr_t>(ptr) % alignment == 0;
}

inline bool can_vectorize_bf16_split(
    const void* effective_input,
    const void* exp_output,
    const void* sm_output) {
  return is_aligned_for(effective_input, alignof(uint4)) &&
         is_aligned_for(exp_output, alignof(uint2)) &&
         is_aligned_for(sm_output, alignof(uint2));
}

inline bool can_vectorize_bf16_merge(
    const void* exp_input,
    const void* sm_input,
    const void* effective_output) {
  return is_aligned_for(exp_input, alignof(uint2)) &&
         is_aligned_for(sm_input, alignof(uint2)) &&
         is_aligned_for(effective_output, alignof(uint4));
}

inline bool can_vectorize_fp16_split(
    const void* effective_input,
    const void* exp_output,
    const void* sm_output) {
  return is_aligned_for(effective_input, alignof(uint4)) &&
         is_aligned_for(exp_output, alignof(uint2)) &&
         is_aligned_for(sm_output, alignof(uint4));
}

inline bool can_vectorize_fp16_merge(
    const void* exp_input,
    const void* sm_input,
    const void* effective_output) {
  return is_aligned_for(exp_input, alignof(uint2)) &&
         is_aligned_for(sm_input, alignof(uint4)) &&
         is_aligned_for(effective_output, alignof(uint4));
}

inline bool can_vectorize_fp32_split(
    const void* effective_input,
    const void* exp_output,
    const void* sm_output) {
  return is_aligned_for(effective_input, alignof(uint4)) &&
         is_aligned_for(exp_output, alignof(std::uint32_t)) &&
         is_aligned_for(sm_output, alignof(std::uint32_t));
}

inline bool can_vectorize_fp32_merge(
    const void* exp_input,
    const void* sm_input,
    const void* effective_output) {
  return is_aligned_for(exp_input, alignof(std::uint32_t)) &&
         is_aligned_for(sm_input, alignof(std::uint32_t)) &&
         is_aligned_for(effective_output, alignof(uint4));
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

struct Fp16SplitPack8 {
  uint2 exp;
  uint4 sm;
};

__device__ __forceinline__ Fp16SplitPack8 split_fp16_pack8(uint4 input) {
  const std::uint32_t input_words[4] = {
      input.x, input.y, input.z, input.w};
  std::uint32_t exp_words[2] = {0, 0};
  std::uint32_t sm_words[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < kFp16VectorWidth; ++i) {
    const std::uint16_t bits = static_cast<std::uint16_t>(
        input_words[i / 2] >> ((i % 2) * 16));
    const std::uint8_t exp_byte =
        static_cast<std::uint8_t>((bits >> 10) & 0x1Fu);
    const std::uint16_t sm_value = static_cast<std::uint16_t>(
        (((bits >> 15) & 0x1u) << 10) | (bits & 0x03FFu));
    exp_words[i / 4] |=
        static_cast<std::uint32_t>(exp_byte) << ((i % 4) * 8);
    sm_words[i / 2] |=
        static_cast<std::uint32_t>(sm_value) << ((i % 2) * 16);
  }
  Fp16SplitPack8 result{};
  result.exp = make_uint2(exp_words[0], exp_words[1]);
  result.sm = make_uint4(
      sm_words[0], sm_words[1], sm_words[2], sm_words[3]);
  return result;
}

__device__ __forceinline__ uint4 merge_fp16_pack8(uint2 exp, uint4 sm) {
  const std::uint32_t exp_words[2] = {exp.x, exp.y};
  const std::uint32_t sm_words[4] = {sm.x, sm.y, sm.z, sm.w};
  std::uint32_t output_words[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < kFp16VectorWidth; ++i) {
    const std::uint16_t sm_value = static_cast<std::uint16_t>(
        sm_words[i / 2] >> ((i % 2) * 16));
    const std::uint16_t exp_value = static_cast<std::uint16_t>(
        (exp_words[i / 4] >> ((i % 4) * 8)) & 0x1Fu);
    const std::uint16_t bits = static_cast<std::uint16_t>(
        ((sm_value >> 10) & 0x1u) << 15 |
        exp_value << 10 |
        (sm_value & 0x03FFu));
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

} // namespace tensor_cucomp::split_merge
