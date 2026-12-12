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
#include "velox/dwio/nimble/encodings/tests/EncodingViewTestUtils.h"

#include <atomic>
#include <functional>
#include <random>
#include <thread>

#include <gtest/gtest.h>

#include "velox/dwio/nimble/encodings/FrequencyPartitionEncoding.h"
#include "velox/dwio/nimble/encodings/RLEEncoding.h"
#include "velox/dwio/nimble/encodings/SubIntSplitEncoding.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/encodings/subintsplit/CostModel.h"
#include "velox/dwio/nimble/encodings/views/FrequencyPartitionEncodingView.h"
#include "velox/dwio/nimble/encodings/views/RLEEncodingView.h"

using namespace facebook;

namespace {

// The encoding a nested stream takes, given its parent and identifier.
using NestedChoice = std::function<
    nimble::EncodingType(nimble::EncodingType, nimble::NestedEncodingIdentifier)>;

// Selects `type` for its stream and asks `choice` for every stream below.
template <typename T>
class ForcedPolicy final : public nimble::EncodingSelectionPolicy<T> {
  using physicalType = typename nimble::TypeTraits<T>::physicalType;

 public:
  ForcedPolicy(nimble::EncodingType type, NestedChoice choice)
      : type_{type}, choice_{std::move(choice)} {}

  nimble::EncodingSelectionResult select(
      std::span<const physicalType> /*values*/,
      const nimble::Statistics<physicalType>& /*statistics*/,
      const nimble::Encoding::Options& /*options*/) override {
    return {.encodingType = type_};
  }

  nimble::EncodingSelectionResult selectNullable(
      std::span<const physicalType> /*values*/,
      std::span<const bool> /*nulls*/,
      const nimble::Statistics<physicalType>& /*statistics*/,
      const nimble::Encoding::Options& /*options*/) override {
    return {.encodingType = nimble::EncodingType::Nullable};
  }

  std::unique_ptr<nimble::EncodingSelectionPolicyBase> createImpl(
      nimble::EncodingType parent,
      nimble::NestedEncodingIdentifier identifier,
      nimble::DataType type) override {
    UNIQUE_PTR_FACTORY(type, ForcedPolicy, choice_(parent, identifier), choice_);
  }

 private:
  const nimble::EncodingType type_;
  const NestedChoice choice_;
};

class StoredOpenIndexTest : public nimble::test::EncodingViewTest {
 protected:
  // Rows of runs whose lengths are drawn from [1, maxRun].
  template <typename T>
  nimble::Vector<T> runs(uint32_t rows, uint32_t maxRun, uint32_t seed) {
    std::mt19937 rng{seed};
    std::uniform_int_distribution<uint32_t> runLength{1, maxRun};
    nimble::Vector<T> values{pool_.get()};
    values.reserve(rows);
    T previous{};
    while (values.size() < rows) {
      T value = static_cast<T>(rng() % 97);
      if (value == previous) {
        value = static_cast<T>(value + 1);
      }
      previous = value;
      for (uint32_t i = runLength(rng); i > 0 && values.size() < rows; --i) {
        values.push_back(value);
      }
    }
    return values;
  }

  template <typename T>
  std::string_view encodeRle(
      const nimble::Vector<T>& values,
      nimble::EncodingType lengths,
      bool storedOpenIndex) {
    nimble::Encoding::Options options = rleOptions(storedOpenIndex);
    auto policy = std::make_unique<ForcedPolicy<T>>(
        nimble::EncodingType::RLE,
        [lengths](nimble::EncodingType parent,
                  nimble::NestedEncodingIdentifier identifier) {
          return parent == nimble::EncodingType::RLE &&
                  identifier ==
                      nimble::EncodingIdentifiers::RunLength::RunLengths
              ? lengths
              : nimble::EncodingType::Trivial;
        });
    return nimble::EncodingFactory::encode<T>(
        std::move(policy),
        std::span<const T>{values.data(), values.size()},
        *buffer_,
        options);
  }

  static nimble::Encoding::Options rleOptions(bool storedOpenIndex) {
    nimble::Encoding::Options options;
    options.storedOpenIndex = storedOpenIndex;
    options.frequencyPartitionIndex =
        static_cast<uint8_t>(nimble::FreqPartIndexType::TierTagArray);
    return options;
  }

  // First rows of every 64th run: the rows the run-start directory names.
  template <typename T>
  static std::vector<uint32_t> directoryRows(const nimble::Vector<T>& values) {
    std::vector<uint32_t> rows;
    uint32_t run = 0;
    for (uint32_t row = 0; row < values.size(); ++row) {
      if (row == 0 || values[row] != values[row - 1]) {
        if (run % nimble::rle::kRunStartStride == 0) {
          rows.push_back(row);
        }
        ++run;
      }
    }
    return rows;
  }

  template <typename T>
  void expectValues(
      const nimble::EncodingView& view,
      const nimble::Vector<T>& values,
      uint32_t offset,
      uint32_t length) {
    std::vector<T> actual(length);
    view.read(offset, length, actual.data());
    for (uint32_t i = 0; i < length; ++i) {
      ASSERT_EQ(actual[i], values[offset + i])
          << "range " << offset << "+" << length << " row " << offset + i;
    }
  }

  // Reads around every directory row, each pattern on a view opened fresh so
  // that it fills the groups it touches itself.
  template <typename T>
  void expectRleReads(
      const nimble::Vector<T>& values,
      nimble::EncodingType lengths,
      bool expectLazy) {
    SCOPED_TRACE(fmt::format("lengths={}", toString(lengths)));
    const auto options = rleOptions(true);
    const auto serialized = encodeRle(values, lengths, true);
    const auto rowCount = static_cast<uint32_t>(values.size());
    const auto open = [&] {
      auto view = nimble::createEncodingView(serialized, pool_.get(), options);
      EXPECT_NE(view, nullptr);
      auto* typed = dynamic_cast<nimble::RLEEncodingView<T>*>(view.get());
      EXPECT_NE(typed, nullptr);
      if (typed != nullptr) {
        EXPECT_EQ(typed->opensLazily(), expectLazy);
      }
      return view;
    };
    const auto boundaries = directoryRows(values);
    const std::span<const T> rows{values.data(), values.size()};

    // The decoder that materializes skips the directory.
    {
      auto encoding = nimble::EncodingFactory().create(
          *pool_, serialized, nullptr, options);
      std::vector<T> decoded(rowCount);
      encoding->materialize(rowCount, decoded.data());
      ASSERT_TRUE(std::equal(decoded.begin(), decoded.end(), values.begin()));
    }
    // Point reads, descending so no read finds its group filled by a scan.
    {
      auto view = open();
      for (auto it = boundaries.rbegin(); it != boundaries.rend(); ++it) {
        for (const uint32_t row : {*it + 1, *it, *it == 0 ? 0 : *it - 1}) {
          if (row < rowCount) {
            T value;
            view->readAt(row, &value);
            ASSERT_EQ(value, values[row]) << "row " << row;
          }
        }
      }
      T last;
      view->readAt(rowCount - 1, &last);
      ASSERT_EQ(last, values[rowCount - 1]);
    }
    // Ranges that end on, straddle and start on a directory row, short and
    // long enough for the bulk run-value read.
    {
      auto view = open();
      for (const uint32_t boundary : boundaries) {
        for (const uint32_t length : {1u, 2u, 7u, 300u, 600u, 5'000u}) {
          for (const uint32_t back : {0u, 1u, 3u, length}) {
            if (back > boundary) {
              continue;
            }
            const uint32_t offset = boundary - back;
            expectValues(
                *view, values, offset, std::min(length, rowCount - offset));
          }
        }
      }
      expectValues(*view, values, 0, rowCount);
    }
    // Range lists: ascending across every directory row, sparse, and
    // with a long range in the middle.
    {
      std::vector<std::pair<uint32_t, uint32_t>> ascending;
      for (const uint32_t boundary : boundaries) {
        if (boundary >= 2 && boundary + 2 <= rowCount) {
          ascending.emplace_back(boundary - 2, 4);
        }
      }
      auto view = open();
      nimble::test::expectRangeListRead(*view, rows, ascending);
      std::vector<std::pair<uint32_t, uint32_t>> sparse;
      for (size_t i = 0; i < ascending.size(); i += 7) {
        sparse.push_back(ascending[i]);
      }
      view = open();
      nimble::test::expectRangeListRead(*view, rows, sparse);
      if (rowCount > 4'000) {
        view = open();
        nimble::test::expectRangeListRead(
            *view,
            rows,
            {{5, 3}, {700, 2'048}, {2'748, 1}, {rowCount - 9, 9}});
      }
      view = open();
      nimble::test::expectRangeListReads(*view, values);
    }
  }
};

TEST_F(StoredOpenIndexTest, rleBytesUnchangedWhenOff) {
  const auto values = runs<int32_t>(50'000, 6, 1);
  const auto plain = encodeRle(values, nimble::EncodingType::Trivial, false);
  nimble::Encoding::Options defaults;
  defaults.frequencyPartitionIndex =
      static_cast<uint8_t>(nimble::FreqPartIndexType::TierTagArray);
  auto policy = std::make_unique<ForcedPolicy<int32_t>>(
      nimble::EncodingType::RLE,
      [](nimble::EncodingType, nimble::NestedEncodingIdentifier) {
        return nimble::EncodingType::Trivial;
      });
  const auto reference = nimble::EncodingFactory::encode<int32_t>(
      std::move(policy),
      std::span<const int32_t>{values.data(), values.size()},
      *buffer_,
      defaults);
  EXPECT_EQ(std::string(plain), std::string(reference));
  const auto indexed = encodeRle(values, nimble::EncodingType::Trivial, true);
  EXPECT_GT(indexed.size(), plain.size());
  // One uint32 per 64 runs under the Trivial this test forces, plus the
  // directory's size word and prefix.
  uint32_t runCount = 1;
  for (size_t row = 1; row < values.size(); ++row) {
    runCount += values[row] != values[row - 1];
  }
  EXPECT_LE(
      indexed.size() - plain.size(),
      (runCount / nimble::rle::kRunStartStride + 1) * sizeof(uint32_t) + 16);
}

TEST_F(StoredOpenIndexTest, rleReadsAtDirectoryBoundaries) {
  for (const auto lengths :
       {nimble::EncodingType::Trivial, nimble::EncodingType::FixedBitWidth}) {
    expectRleReads(runs<int32_t>(60'000, 6, 2), lengths, /*expectLazy=*/true);
    expectRleReads(runs<uint8_t>(40'001, 3, 3), lengths, /*expectLazy=*/true);
    expectRleReads(runs<uint64_t>(90'000, 40, 4), lengths, /*expectLazy=*/true);
  }
  // Exactly a whole number of groups, and one run more.
  nimble::Vector<uint16_t> exact{pool_.get()};
  for (uint32_t run = 0; run < 64 * 9; ++run) {
    exact.push_back(static_cast<uint16_t>(run));
    exact.push_back(static_cast<uint16_t>(run));
  }
  expectRleReads(exact, nimble::EncodingType::Trivial, /*expectLazy=*/true);
  exact.push_back(7);
  expectRleReads(exact, nimble::EncodingType::Trivial, /*expectLazy=*/true);
}

TEST_F(StoredOpenIndexTest, rleNestedLengthEncodings) {
  // FrequencyPartition and MainlyConstant lengths are read through their own
  // views; Varint has none and is decoded once on open, behind the same
  // directory.
  for (const auto lengths :
       {nimble::EncodingType::FrequencyPartition,
        nimble::EncodingType::MainlyConstant,
        nimble::EncodingType::Varint}) {
    expectRleReads(runs<int32_t>(70'000, 5, 5), lengths, /*expectLazy=*/true);
    expectRleReads(runs<uint64_t>(30'000, 2, 6), lengths, /*expectLazy=*/true);
  }
}

TEST_F(StoredOpenIndexTest, rleFewRunsCarryNoDirectory) {
  const auto values = runs<int32_t>(600, 6, 7);
  const auto off = encodeRle(values, nimble::EncodingType::Trivial, false);
  const auto on = encodeRle(values, nimble::EncodingType::Trivial, true);
  EXPECT_EQ(std::string(off), std::string(on));
}

TEST_F(StoredOpenIndexTest, rleConcurrentReads) {
  const auto values = runs<int32_t>(200'000, 4, 8);
  const auto serialized =
      encodeRle(values, nimble::EncodingType::FrequencyPartition, true);
  auto view =
      nimble::createEncodingView(serialized, pool_.get(), rleOptions(true));
  ASSERT_NE(view, nullptr);
  std::atomic<bool> failed{false};
  std::vector<std::thread> threads;
  for (uint32_t thread = 0; thread < 8; ++thread) {
    threads.emplace_back([&, thread] {
      std::mt19937 rng{thread};
      std::vector<int32_t> out(700);
      for (int i = 0; i < 3'000; ++i) {
        const uint32_t length = 1 + rng() % 700;
        const uint32_t offset = rng() % (values.size() - length);
        view->read(offset, length, out.data());
        if (!std::equal(
                out.begin(), out.begin() + length, values.begin() + offset)) {
          failed.store(true);
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_FALSE(failed.load());
}

TEST_F(StoredOpenIndexTest, frequencyPartitionReadsFromColdGroups) {
  std::mt19937 rng{9};
  for (const uint32_t rowCount : {5'000u, 8'192u, 100'003u}) {
    nimble::Vector<uint32_t> values{pool_.get()};
    for (uint32_t row = 0; row < rowCount; ++row) {
      // Skewed, with a tail wide enough to reach several tiers.
      const uint32_t draw = rng() % 1000;
      values.push_back(draw < 600 ? draw % 2 : draw < 900 ? draw % 14 : draw);
    }
    nimble::Encoding::Options options = rleOptions(true);
    for (const auto tags :
         {nimble::EncodingType::Trivial,
          nimble::EncodingType::FixedBitWidth,
          nimble::EncodingType::RLE}) {
      SCOPED_TRACE(fmt::format("rows={} tags={}", rowCount, toString(tags)));
      auto policy = std::make_unique<ForcedPolicy<uint32_t>>(
          nimble::EncodingType::FrequencyPartition,
          [tags](nimble::EncodingType parent,
                 nimble::NestedEncodingIdentifier identifier) {
            return parent == nimble::EncodingType::FrequencyPartition &&
                    identifier ==
                        nimble::EncodingIdentifiers::FrequencyPartition::
                            TierTags
                ? tags
                : nimble::EncodingType::Trivial;
          });
      const auto serialized = nimble::EncodingFactory::encode<uint32_t>(
          std::move(policy),
          std::span<const uint32_t>{values.data(), values.size()},
          *buffer_,
          options);
      const auto open = [&] {
        auto view =
            nimble::createEncodingView(serialized, pool_.get(), options);
        auto* typed = dynamic_cast<
            nimble::FrequencyPartitionEncodingView<uint32_t>*>(view.get());
        EXPECT_NE(typed, nullptr);
        if (typed != nullptr) {
          EXPECT_TRUE(typed->opensLazily());
        }
        return view;
      };
      // Each shape on a fresh view: points descending, ranges ending on,
      // straddling and starting on a group, then a range list.
      auto view = open();
      for (uint32_t row = rowCount; row-- > 0;) {
        if (row % 1024 <= 1 || row % 1024 == 1023 || row % 97 == 0) {
          uint32_t value;
          view->readAt(row, &value);
          ASSERT_EQ(value, values[row]) << "row " << row;
        }
      }
      view = open();
      for (uint32_t group = rowCount / 1024 + 1; group-- > 0;) {
        const uint32_t boundary = group * 1024;
        for (const uint32_t length : {1u, 2u, 255u, 1'024u, 1'025u, 3'000u}) {
          for (const uint32_t back : {0u, 1u, length, length / 2}) {
            if (back > boundary || boundary - back >= rowCount) {
              continue;
            }
            const uint32_t offset = boundary - back;
            expectValues(
                *view, values, offset, std::min(length, rowCount - offset));
          }
        }
      }
      view = open();
      nimble::test::expectRangeListReads(*view, values);
      view = open();
      expectValues(*view, values, 0, rowCount);
    }
  }
}

TEST_F(StoredOpenIndexTest, subIntSplitRoundTrips) {
  // A run-structured high field, a skewed middle field and a random low
  // field, so sections take RLE and FrequencyPartition among others.
  constexpr uint32_t kRows = 150'000;
  std::mt19937_64 rng{10};
  nimble::Vector<uint64_t> values{pool_.get()};
  uint64_t high = 0;
  for (uint32_t row = 0; row < kRows; ++row) {
    if (rng() % 5 == 0) {
      ++high;
    }
    const uint64_t draw = rng() % 1000;
    const uint64_t middle = draw < 700 ? draw % 2 : draw < 950 ? draw % 9 : draw;
    values.push_back((high << 40) | (middle << 20) | (rng() & 0xfff));
  }
  size_t sizes[2];
  for (const bool storedOpenIndex : {false, true}) {
    nimble::Encoding::Options options;
    options.storedOpenIndex = storedOpenIndex;
    auto tuning = nimble::subintsplit::kDefaultTuningConfig;
    tuning.selector.storedOpenIndex = storedOpenIndex;
    const auto serialized = nimble::test::
        Encoder<nimble::SubIntSplitEncoding<uint64_t>>::encodeWithTuning(
            *buffer_,
            values,
            tuning,
            nimble::CompressionType::Uncompressed,
            options,
            /*realNestedSelection=*/true);
    sizes[storedOpenIndex] = serialized.size();
    auto view = nimble::createEncodingView(serialized, pool_.get(), options);
    ASSERT_NE(view, nullptr);
    ASSERT_EQ(view->encodingType(), nimble::EncodingType::SubIntSplit);
    nimble::test::expectRangeListReads(*view, values);
    view = nimble::createEncodingView(serialized, pool_.get(), options);
    expectValues(*view, values, 0, kRows);
    auto encoding =
        nimble::EncodingFactory().create(*pool_, serialized, nullptr, options);
    std::vector<uint64_t> decoded(kRows);
    encoding->materialize(kRows, decoded.data());
    ASSERT_TRUE(std::equal(decoded.begin(), decoded.end(), values.begin()));
  }
  EXPECT_GE(sizes[1], sizes[0]);
  // Under a bit per row for the index over the whole column.
  EXPECT_LE(sizes[1] - sizes[0], kRows / 8);
}

TEST_F(StoredOpenIndexTest, plannerPricesTheIndex) {
  // The planner's prices: ten bits per 64 runs of these lengths, and
  // eleven bits per tier and 1024 rows.
  nimble::subintsplit::SectionMetrics metrics;
  metrics.avgRunLength = 3.0;
  metrics.uniqueCount = 97;
  constexpr size_t kRows = 3'000'000;
  EXPECT_DOUBLE_EQ(
      nimble::subintsplit::storedRunStartsCostBits(metrics, kRows),
      1e6 / 64.0 * 10.0);
  EXPECT_DOUBLE_EQ(
      nimble::subintsplit::storedTagGroupCountsCostBits(metrics, kRows),
      kRows / 1024.0 * 11.0 *
          nimble::subintsplit::frequencyPartitionNumTiers(97));
  metrics.avgRunLength = 1e5;
  EXPECT_EQ(nimble::subintsplit::storedRunStartsCostBits(metrics, kRows), 0.0);
}

} // namespace
