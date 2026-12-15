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
#include <gtest/gtest.h>

#include <array>
#include <vector>

#include "folly/Random.h"
#include "velox/dwio/common/Lemire/BitPacking/bitpackinghelpers.h"
#include "velox/dwio/nimble/common/SimdBitUnpack.h"

using namespace ::facebook;

#ifdef __AVX2__
// The SIMD group unpack against FastPFor's scalar one, widths 1 to 25, 32-bit
// and 64-bit outputs, random data.
TEST(SimdBitUnpackTests, groupMatchesFastPFor) {
  folly::Random::DefaultGenerator rng(20261215);
  for (uint32_t width = 1; width <= nimble::simdunpack::kMaxWidth; ++width) {
    for (int trial = 0; trial < 50; ++trial) {
      // 32 values need `width` words; 16 bytes of slack are readable.
      std::vector<uint32_t> packed(width + 8);
      for (auto& word : packed) {
        word = folly::Random::rand32(rng);
      }
      std::array<uint32_t, 32> expected32;
      std::array<uint64_t, 32> expected64;
      facebook::velox::fastpforlib::fastunpack(
          packed.data(), expected32.data(), width);
      facebook::velox::fastpforlib::fastunpack(
          packed.data(), expected64.data(), width);
      std::array<uint32_t, 32> got32{};
      std::array<uint64_t, 32> got64{};
      ASSERT_TRUE(nimble::simdunpack::unpackGroup32(
          packed.data(), width, got32.data(), 32));
      ASSERT_TRUE(nimble::simdunpack::unpackGroup32(
          packed.data(), width, got64.data(), 32));
      ASSERT_EQ(got32, expected32) << width;
      ASSERT_EQ(got64, expected64) << width;
    }
  }
  std::array<uint32_t, 32> out;
  std::vector<uint32_t> packed(64);
  EXPECT_FALSE(nimble::simdunpack::unpackGroup32(packed.data(), 26, out.data(), 64));
  EXPECT_FALSE(nimble::simdunpack::unpackGroup32(packed.data(), 8, out.data(), 8));
}
#endif
