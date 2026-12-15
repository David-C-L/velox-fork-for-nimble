/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <array>
#include <cstdint>
#include <cstring>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace facebook::nimble::simdunpack {

/// Horizontal unpack of LSB-first bit-packed values (value i at bits
/// [i * bitWidth, (i + 1) * bitWidth) of the stream), eight values per step,
/// with an optional baseline added. Needs AVX2; without it kAvailable is false
/// and callers keep their scalar loops. Widths 1 to 25: a value and its
/// in-byte shift then fit in the 32 bits that a byte shuffle gathers.
///
/// A step reads bitWidth bytes of data but loads two 16-byte vectors, so a
/// caller must say how far reads are safe (see stepsWithin).
#ifdef __AVX2__
inline constexpr bool kAvailable = true;
#else
inline constexpr bool kAvailable = false;
#endif

inline constexpr uint32_t kMaxWidth = 25;
inline constexpr uint32_t kValuesPerStep = 8;

/// Offset of the second 16-byte load of a step, from the step's first byte.
inline constexpr uint32_t secondLoadOffset(uint32_t bitWidth) {
  return (4 * bitWidth) >> 3;
}

/// Number of steps, starting at `first`, whose loads stay below `limit`
/// (steps of `bitWidth` bytes each), at most `want`.
inline uint64_t stepsWithin(
    const uint8_t* first,
    const uint8_t* limit,
    uint32_t bitWidth,
    uint64_t want) {
  const uint64_t tail = secondLoadOffset(bitWidth) + 16;
  if (limit < first + tail) {
    return 0;
  }
  const uint64_t fit = static_cast<uint64_t>(limit - first - tail) / bitWidth + 1;
  return fit < want ? fit : want;
}

#ifdef __AVX2__

struct Tables {
  // Per width: 32 shuffle indices, then 8 right-shift counts.
  alignas(32) uint8_t shuffle[kMaxWidth + 1][32];
  alignas(32) uint32_t shift[kMaxWidth + 1][8];
  Tables() {
    std::memset(shuffle, 0x80, sizeof(shuffle));
    std::memset(shift, 0, sizeof(shift));
    for (uint32_t w = 1; w <= kMaxWidth; ++w) {
      for (uint32_t v = 0; v < 8; ++v) {
        const uint32_t lane = v / 4;
        const uint64_t bit = static_cast<uint64_t>(v) * w;
        const uint32_t laneBase = lane == 0 ? 0 : secondLoadOffset(w);
        const uint32_t rel = static_cast<uint32_t>(bit >> 3) - laneBase;
        for (uint32_t j = 0; j < 4; ++j) {
          shuffle[w][lane * 16 + (v % 4) * 4 + j] =
              static_cast<uint8_t>(rel + j);
        }
        shift[w][v] = static_cast<uint32_t>(bit & 7);
      }
    }
  }
};

inline const Tables& tables() {
  static const Tables t;
  return t;
}

template <typename OutT, bool kBaseline>
inline void unpackSteps(
    const uint8_t* src,
    uint32_t bitWidth,
    uint64_t steps,
    OutT* dst,
    OutT baseline) {
  const auto& t = tables();
  const __m256i shuffle = _mm256_load_si256(
      reinterpret_cast<const __m256i*>(t.shuffle[bitWidth]));
  const __m256i shift =
      _mm256_load_si256(reinterpret_cast<const __m256i*>(t.shift[bitWidth]));
  const __m256i mask = _mm256_set1_epi32(static_cast<int>((1u << bitWidth) - 1));
  const uint32_t second = secondLoadOffset(bitWidth);
  __m256i base;
  if constexpr (sizeof(OutT) == 4) {
    base = _mm256_set1_epi32(static_cast<int32_t>(baseline));
  } else {
    base = _mm256_set1_epi64x(static_cast<int64_t>(baseline));
  }
  for (uint64_t s = 0; s < steps; ++s) {
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    const __m128i hi =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + second));
    __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    v = _mm256_shuffle_epi8(v, shuffle);
    v = _mm256_srlv_epi32(v, shift);
    v = _mm256_and_si256(v, mask);
    if constexpr (sizeof(OutT) == 4) {
      if constexpr (kBaseline) {
        v = _mm256_add_epi32(v, base);
      }
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), v);
    } else {
      __m256i a =
          _mm256_cvtepu32_epi64(_mm256_castsi256_si128(v));
      __m256i b =
          _mm256_cvtepu32_epi64(_mm256_extracti128_si256(v, 1));
      if constexpr (kBaseline) {
        a = _mm256_add_epi64(a, base);
        b = _mm256_add_epi64(b, base);
      }
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), a);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 4), b);
    }
    src += bitWidth;
    dst += 8;
  }
}

/// One FastPFor group of 32 values (bitWidth 32-bit words, LSB-first) into
/// `dst`, when the SIMD kernel applies: AVX2, width 1 to 25, and at least 16
/// readable bytes after the group (the caller's `readableAfter`). Returns
/// false, having written nothing, when it does not.
template <typename OutT>
inline bool unpackGroup32(
    const void* group,
    uint32_t bitWidth,
    OutT* dst,
    uint64_t readableAfter) {
  if (bitWidth < 1 || bitWidth > kMaxWidth || readableAfter < 16) {
    return false;
  }
  unpackSteps<OutT, false>(
      static_cast<const uint8_t*>(group), bitWidth, 4, dst, OutT{0});
  return true;
}

#endif // __AVX2__

} // namespace facebook::nimble::simdunpack
