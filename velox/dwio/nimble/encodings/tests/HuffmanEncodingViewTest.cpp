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

#include "velox/buffer/BufferPool.h"
#include "velox/dwio/nimble/encodings/HuffmanEncoding.h"
#include "velox/dwio/nimble/encodings/tests/EncodingViewTestUtils.h"

using namespace facebook;

using HuffmanEncodingViewTest = nimble::test::EncodingViewTest;

TEST_F(HuffmanEncodingViewTest, readsAcrossCheckpoints) {
  nimble::Vector<int32_t> values{pool_.get()};
  values.reserve(1025);
  for (uint32_t row = 0; row < 1025; ++row) {
    values.push_back(row % 13 == 0 ? -7 : static_cast<int32_t>(row % 5));
  }
  expectReads<nimble::HuffmanEncoding<int32_t>>(
      values, {1024, 0, 255, 256, 257, 511, 512, 768});
}

TEST_F(HuffmanEncodingViewTest, readsAllIntegralTypes) {
  expectReads<nimble::HuffmanEncoding<int8_t>>(
      makeVector<int8_t>({-2, -1, 0, 1, 2}), {4, 0, 2});
  expectReads<nimble::HuffmanEncoding<uint8_t>>(
      makeVector<uint8_t>({0, 1, 2, 3, 4}), {3, 1, 4});
  expectReads<nimble::HuffmanEncoding<int16_t>>(
      makeVector<int16_t>({-100, 0, 100, -100}), {3, 2, 0});
  expectReads<nimble::HuffmanEncoding<uint16_t>>(
      makeVector<uint16_t>({0, 100, 1000, 100}), {2, 0, 3});
  expectReads<nimble::HuffmanEncoding<int32_t>>(
      makeVector<int32_t>({-1000, 0, 1000, -1000}), {1, 3, 2});
  expectReads<nimble::HuffmanEncoding<uint32_t>>(
      makeVector<uint32_t>({0, 1000, 100000, 1000}), {2, 1, 0});
  expectReads<nimble::HuffmanEncoding<int64_t>>(
      makeVector<int64_t>({-100000, 0, 100000, -100000}), {3, 0, 2});
  expectReads<nimble::HuffmanEncoding<uint64_t>>(
      makeVector<uint64_t>({0, 100000, 1000000, 100000}), {2, 0, 3});
}

TEST_F(HuffmanEncodingViewTest, concurrent) {
  expectConcurrentReads<nimble::HuffmanEncoding<uint32_t>>(
      randomNarrowUnsigned<uint32_t>(/*seed=*/41),
      randomizedPositions(/*seed=*/42));
}

TEST_F(HuffmanEncodingViewTest, reusesMetadataBuffers) {
  auto values = randomNarrowUnsigned<uint32_t>(/*seed=*/43);
  const auto encoded =
      nimble::test::Encoder<nimble::HuffmanEncoding<uint32_t>>::encode(
          *buffer_, values);
  const std::vector<char> encodedStorage{encoded.begin(), encoded.end()};

  auto decodePool = velox::memory::deprecatedAddDefaultLeafMemoryPool();
  velox::BufferPool bufferPool{velox::BufferPool::kDefaultCapacity};
  const nimble::Encoding::Options options{.bufferPool = &bufferPool};

  auto readAndRelease = [&]() {
    auto view = nimble::createEncodingView(
        {encodedStorage.data(), encodedStorage.size()},
        decodePool.get(),
        options);
    uint32_t value;
    view->readAt(768, &value);
    EXPECT_EQ(value, values[768]);
  };

  readAndRelease();
  const auto numAllocsAfterFirstView = decodePool->stats().numAllocs;
  EXPECT_GT(bufferPool.size(), 0);

  readAndRelease();
  EXPECT_EQ(decodePool->stats().numAllocs, numAllocsAfterFirstView);
}

namespace {

// Values over `alphabet` symbols. `skew` 0 is uniform; larger values make
// low symbols exponentially more frequent, which drives rare symbols to the
// longest codes and the encoder to length-limit them.
template <typename T>
nimble::Vector<T> skewedValues(
    velox::memory::MemoryPool* pool,
    uint32_t rows,
    uint32_t alphabet,
    uint32_t skew,
    uint32_t seed) {
  std::mt19937 rng{seed};
  nimble::Vector<T> values{pool};
  values.reserve(rows);
  for (uint32_t row = 0; row < rows; ++row) {
    uint32_t symbol = rng() % alphabet;
    for (uint32_t i = 0; i < skew; ++i) {
      symbol = std::min(symbol, static_cast<uint32_t>(rng() % alphabet));
    }
    // Every symbol at least once where the stream is long enough, so the
    // alphabet has the asked size.
    values.push_back(static_cast<T>((row < alphabet ? row : symbol) * 3 + 1));
  }
  return values;
}

} // namespace

// huffman::Decoder against the reference decoder (one code at a time from the
// nearest checkpoint) and against the input: bulk decode in pieces, every
// point, and ranges starting and ending on, before and after every multiple
// of the checkpoint stride and of the eight-block lane group.
TEST_F(HuffmanEncodingViewTest, decoderMatchesReference) {
  struct Shape {
    uint32_t rows;
    uint32_t alphabet;
    uint32_t skew;
  };
  const std::vector<Shape> shapes{
      {2, 2, 0},         {3, 2, 0},         {255, 3, 1},
      {256, 5, 2},       {257, 16, 0},      {2'047, 40, 3},
      {2'048, 2, 6},     {2'049, 300, 1},   {4'096, 4'096, 0},
      {5'000, 4'096, 2}, {9'000, 1'000, 8}, {70'001, 4'096, 12},
      {70'000, 17, 20},  {40'000, 2, 1},    {33'333, 4'000, 30},
  };
  uint32_t longestCode = 0;
  for (const auto& shape : shapes) {
    SCOPED_TRACE(fmt::format(
        "rows={} alphabet={} skew={}", shape.rows, shape.alphabet, shape.skew));
    const auto values = skewedValues<uint32_t>(
        pool_.get(), shape.rows, shape.alphabet, shape.skew, shape.rows);
    const auto serialized =
        nimble::test::Encoder<nimble::HuffmanEncoding<uint32_t>>::encode(
            *buffer_, values);
    const uint32_t rows = shape.rows;
    {
      const char* pos = serialized.data() +
          nimble::EncodingPrefix::prefixSize(serialized, false);
      nimble::varint::readVarint32(&pos);
      longestCode = std::max<uint32_t>(longestCode, static_cast<uint8_t>(*pos));
    }
    nimble::Encoding::Options referenceOptions;
    referenceOptions.huffmanReferenceDecoder = true;
    auto reference =
        nimble::createEncodingView(serialized, pool_.get(), referenceOptions);
    auto view = nimble::createEncodingView(serialized, pool_.get(), {});

    // Bulk decode through the encoding, whole and in ragged pieces.
    for (const uint32_t piece : {rows, 1u, 255u, 256u, 300u, 2'048u, 5'000u}) {
      nimble::HuffmanEncoding<uint32_t> encoding{*pool_, serialized};
      std::vector<uint32_t> decoded(rows);
      for (uint32_t done = 0; done < rows;) {
        const uint32_t count = std::min(piece, rows - done);
        encoding.materialize(count, decoded.data() + done);
        done += count;
      }
      ASSERT_TRUE(std::equal(decoded.begin(), decoded.end(), values.begin()))
          << "piece " << piece;
      if (piece == 1 && rows > 3'000) {
        break;
      }
    }
    // Skips between reads.
    {
      nimble::HuffmanEncoding<uint32_t> encoding{*pool_, serialized};
      std::vector<uint32_t> decoded(rows);
      for (uint32_t row = 0; row < rows;) {
        const uint32_t skip = std::min<uint32_t>(row % 700, rows - row);
        encoding.skip(skip);
        row += skip;
        const uint32_t count = std::min<uint32_t>(1 + row % 2'300, rows - row);
        encoding.materialize(count, decoded.data());
        ASSERT_TRUE(std::equal(
            decoded.begin(), decoded.begin() + count, values.begin() + row))
            << "row " << row;
        row += count;
      }
    }
    // Every point.
    for (uint32_t row = 0; row < rows; ++row) {
      uint32_t expected;
      uint32_t actual;
      reference->readAt(row, &expected);
      view->readAt(row, &actual);
      ASSERT_EQ(actual, expected) << "row " << row;
      ASSERT_EQ(actual, values[row]) << "row " << row;
    }
    // Ranges around every boundary.
    std::vector<uint32_t> expected(rows);
    std::vector<uint32_t> actual(rows);
    const auto checkRange = [&](uint32_t offset, uint32_t length) {
      if (offset >= rows) {
        return;
      }
      length = std::min(length, rows - offset);
      reference->read(offset, length, expected.data());
      view->read(offset, length, actual.data());
      ASSERT_TRUE(std::equal(
          actual.begin(), actual.begin() + length, expected.begin()))
          << "range " << offset << "+" << length;
      ASSERT_TRUE(std::equal(
          actual.begin(), actual.begin() + length, values.begin() + offset))
          << "range " << offset << "+" << length;
    };
    checkRange(0, 0);
    checkRange(0, rows);
    for (uint32_t boundary = 0; boundary <= rows; boundary += 256) {
      for (const uint32_t back : {0u, 1u, 255u}) {
        if (back > boundary) {
          continue;
        }
        for (const uint32_t length :
             {1u, 2u, 4u, 5u, 255u, 256u, 257u, 2'047u, 2'048u, 2'049u, 4'097u}) {
          checkRange(boundary - back, length);
        }
      }
      checkRange(boundary + 1, 3);
      checkRange(boundary, rows);
    }
  }
  // The shapes reach the longest code the format allows.
  EXPECT_EQ(longestCode, nimble::HuffmanEncoding<uint32_t>::kMaxCodeBits);
}

TEST_F(HuffmanEncodingViewTest, decoderMatchesReferenceAcrossTypes) {
  const auto check = [&](auto values) {
    using T = std::remove_cvref_t<decltype(values[0])>;
    const auto serialized =
        nimble::test::Encoder<nimble::HuffmanEncoding<T>>::encode(
            *buffer_, values);
    nimble::Encoding::Options referenceOptions;
    referenceOptions.huffmanReferenceDecoder = true;
    auto reference =
        nimble::createEncodingView(serialized, pool_.get(), referenceOptions);
    auto view = nimble::createEncodingView(serialized, pool_.get(), {});
    const auto rows = static_cast<uint32_t>(values.size());
    std::vector<T> expected(rows);
    std::vector<T> actual(rows);
    reference->read(0, rows, expected.data());
    view->read(0, rows, actual.data());
    ASSERT_EQ(actual, expected);
    for (uint32_t row = 0; row < rows; row += 37) {
      T a;
      T b;
      reference->readAt(row, &a);
      view->readAt(row, &b);
      ASSERT_EQ(a, b);
    }
  };
  check(skewedValues<uint8_t>(pool_.get(), 9'000, 80, 3, 1));
  check(skewedValues<int8_t>(pool_.get(), 9'000, 40, 3, 2));
  check(skewedValues<uint16_t>(pool_.get(), 9'000, 3'000, 5, 3));
  check(skewedValues<int16_t>(pool_.get(), 9'000, 3'000, 5, 4));
  check(skewedValues<int32_t>(pool_.get(), 9'000, 200, 9, 5));
  check(skewedValues<uint64_t>(pool_.get(), 9'000, 4'096, 1, 6));
  check(skewedValues<int64_t>(pool_.get(), 9'000, 2, 0, 7));
}
