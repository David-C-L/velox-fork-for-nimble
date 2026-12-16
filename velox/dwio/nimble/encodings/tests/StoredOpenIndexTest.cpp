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
#include "velox/dwio/nimble/encodings/BlockBitPackingEncoding.h"
#include "velox/dwio/nimble/encodings/DeltaEncoding.h"
#include "velox/dwio/nimble/encodings/FixedBitWidthEncoding.h"
#include "velox/dwio/nimble/encodings/ForEncoding.h"
#include "velox/dwio/nimble/encodings/MainlyConstantEncoding.h"
#include "velox/dwio/nimble/encodings/views/DeltaEncodingView.h"
#include "velox/dwio/nimble/encodings/views/FrequencyPartitionEncodingView.h"
#include "velox/dwio/nimble/encodings/views/MainlyConstantEncodingView.h"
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

  // Encodes `values` as `root`, with `choice` deciding every nested stream.
  template <typename T>
  std::string_view encodeForced(
      const nimble::Vector<T>& values,
      nimble::EncodingType root,
      NestedChoice choice,
      bool storedOpenIndex) {
    auto policy = std::make_unique<ForcedPolicy<T>>(root, std::move(choice));
    return nimble::EncodingFactory::encode<T>(
        std::move(policy),
        std::span<const T>{values.data(), values.size()},
        *buffer_,
        rleOptions(storedOpenIndex));
  }

  static nimble::EncodingType
  allTrivial(nimble::EncodingType, nimble::NestedEncodingIdentifier) {
    return nimble::EncodingType::Trivial;
  }

  // Range lists that start, end and straddle multiples of `stride`.
  static std::vector<std::vector<std::pair<uint32_t, uint32_t>>> boundaryLists(
      uint32_t rowCount,
      uint32_t stride) {
    std::vector<std::pair<uint32_t, uint32_t>> straddling;
    std::vector<std::pair<uint32_t, uint32_t>> sparse;
    for (uint32_t at = stride; at + 3 < rowCount; at += stride) {
      straddling.emplace_back(at - 2, 4);
      if ((at / stride) % 7 == 3) {
        sparse.emplace_back(at, 1);
      }
    }
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> lists{
        straddling, sparse, {{0, 1}, {rowCount - 1, 1}}, {{0, rowCount}}};
    if (rowCount > 6 * stride + 700) {
      lists.push_back(
          {{1, 2}, {3 * stride - 1, 2 * stride + 600}, {rowCount - 5, 5}});
    }
    return lists;
  }

  // Opens a view over a private copy of `serialized`, overwrites every byte
  // the view does not name for `ranges`, and reads them: the spans a view
  // reports must hold everything the read loads.
  template <typename T>
  void expectSpansCoverRead(
      std::string_view serialized,
      const nimble::Vector<T>& values,
      const std::vector<std::pair<uint32_t, uint32_t>>& ranges) {
    std::string copy{serialized};
    const auto options = rleOptions(true);
    auto view = nimble::detail::createTypedEncodingViewOrMaterialized<T>(
        copy, pool_.get(), options);
    ASSERT_NE(view, nullptr);
    std::vector<nimble::RowRange> rowRanges;
    for (const auto& [offset, length] : ranges) {
      rowRanges.emplace_back(offset, offset + length);
    }
    std::vector<nimble::EncodingView::ByteSpan> spans;
    view->appendReadSpans(rowRanges, spans);
    std::vector<bool> keep(copy.size(), false);
    for (const auto& span : spans) {
      ASSERT_GE(span.data, copy.data());
      ASSERT_LE(span.data + span.size, copy.data() + copy.size());
      std::fill_n(keep.begin() + (span.data - copy.data()), span.size, true);
    }
    size_t kept = 0;
    for (size_t i = 0; i < copy.size(); ++i) {
      if (keep[i]) {
        ++kept;
      } else {
        copy[i] = static_cast<char>(copy[i] ^ 0x5a);
      }
    }
    lastKeptBytes_ = kept;
    nimble::test::expectRangeListRead(
        *view, std::span<const T>{values.data(), values.size()}, ranges);
  }

  size_t lastKeptBytes_{0};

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

TEST_F(StoredOpenIndexTest, mainlyConstantReadsFromColdBlocks) {
  std::mt19937 rng{21};
  for (const uint32_t rowCount : {4'096u, 5'000u, 70'001u}) {
    nimble::Vector<uint32_t> values{pool_.get()};
    for (uint32_t row = 0; row < rowCount; ++row) {
      values.push_back(rng() % 10 < 8 ? 7 : rng() % 1000);
    }
    for (const auto isCommon :
         {nimble::EncodingType::Trivial,
          nimble::EncodingType::SparseBool,
          nimble::EncodingType::RLE}) {
      SCOPED_TRACE(
          fmt::format("rows={} isCommon={}", rowCount, toString(isCommon)));
      const auto choice = [isCommon](
                              nimble::EncodingType parent,
                              nimble::NestedEncodingIdentifier identifier) {
        return parent == nimble::EncodingType::MainlyConstant &&
                identifier ==
                    nimble::EncodingIdentifiers::MainlyConstant::IsCommon
            ? isCommon
            : nimble::EncodingType::Trivial;
      };
      const auto serialized = encodeForced(
          values, nimble::EncodingType::MainlyConstant, choice, true);
      const auto options = rleOptions(true);
      {
        auto encoding = nimble::EncodingFactory().create(
            *pool_, serialized, nullptr, options);
        std::vector<uint32_t> decoded(rowCount);
        encoding->materialize(rowCount, decoded.data());
        ASSERT_TRUE(
            std::equal(decoded.begin(), decoded.end(), values.begin()));
      }
      for (const auto& list : boundaryLists(rowCount, 512)) {
        auto view =
            nimble::createEncodingView(serialized, pool_.get(), options);
        auto* typed = dynamic_cast<
            nimble::MainlyConstantEncodingView<uint32_t>*>(view.get());
        ASSERT_NE(typed, nullptr);
        EXPECT_TRUE(typed->opensLazily());
        nimble::test::expectRangeListRead(
            *view,
            std::span<const uint32_t>{values.data(), values.size()},
            list);
        expectSpansCoverRead(serialized, values, list);
      }
      auto view = nimble::createEncodingView(serialized, pool_.get(), options);
      for (uint32_t row = rowCount; row-- > 0;) {
        if (row % 512 <= 1 || row % 512 == 511 || row % 89 == 0) {
          uint32_t value;
          view->readAt(row, &value);
          ASSERT_EQ(value, values[row]) << "row " << row;
        }
      }
    }
    const auto off = encodeForced(
        values, nimble::EncodingType::MainlyConstant, allTrivial, false);
    nimble::Encoding::Options defaults;
    defaults.frequencyPartitionIndex = rleOptions(false).frequencyPartitionIndex;
    auto view = nimble::createEncodingView(off, pool_.get(), defaults);
    EXPECT_FALSE(
        dynamic_cast<nimble::MainlyConstantEncodingView<uint32_t>&>(*view)
            .opensLazily());
    EXPECT_LT(
        off.size(),
        encodeForced(
            values, nimble::EncodingType::MainlyConstant, allTrivial, true)
            .size());
  }
}

TEST_F(StoredOpenIndexTest, deltaReadsFromCheckpoints) {
  std::mt19937_64 rng{22};
  for (const uint32_t rowCount : {4'096u, 4'097u, 100'003u}) {
    for (const uint32_t dropEvery : {0u, 1'000u, 7u}) {
      SCOPED_TRACE(fmt::format("rows={} dropEvery={}", rowCount, dropEvery));
      nimble::Vector<uint64_t> values{pool_.get()};
      uint64_t value = 1'000'000;
      for (uint32_t row = 0; row < rowCount; ++row) {
        if (dropEvery != 0 && rng() % dropEvery == 0) {
          value -= std::min<uint64_t>(value, rng() % 5'000);
        } else {
          value += rng() % 300;
        }
        values.push_back(value);
      }
      const auto serialized =
          encodeForced(values, nimble::EncodingType::Delta, allTrivial, true);
      const auto options = rleOptions(true);
      ASSERT_TRUE(nimble::delta::hasCheckpoints(serialized, false));
      {
        auto encoding = nimble::EncodingFactory().create(
            *pool_, serialized, nullptr, options);
        std::vector<uint64_t> decoded(rowCount);
        encoding->materialize(rowCount, decoded.data());
        ASSERT_TRUE(
            std::equal(decoded.begin(), decoded.end(), values.begin()));
      }
      for (const auto& list : boundaryLists(rowCount, 64)) {
        auto view =
            nimble::detail::createTypedEncodingViewOrMaterialized<uint64_t>(
                serialized, pool_.get(), options);
        ASSERT_NE(
            dynamic_cast<nimble::DeltaEncodingView<uint64_t>*>(view.get()),
            nullptr);
        nimble::test::expectRangeListRead(
            *view,
            std::span<const uint64_t>{values.data(), values.size()},
            list);
        expectSpansCoverRead(serialized, values, list);
      }
      const auto off =
          encodeForced(values, nimble::EncodingType::Delta, allTrivial, false);
      EXPECT_FALSE(nimble::delta::hasCheckpoints(off, false));
      EXPECT_LT(off.size(), serialized.size());
    }
  }
  // Run values of an RLE stream are read through the checkpoints.
  nimble::Vector<uint64_t> column{pool_.get()};
  uint64_t value = 5;
  for (uint32_t run = 0; run < 30'000; ++run) {
    value += 1 + rng() % 50;
    for (uint32_t i = 1 + rng() % 3; i > 0; --i) {
      column.push_back(value);
    }
  }
  const auto choice = [](nimble::EncodingType parent,
                         nimble::NestedEncodingIdentifier identifier) {
    return parent == nimble::EncodingType::RLE &&
            identifier == nimble::EncodingIdentifiers::RunLength::RunValues
        ? nimble::EncodingType::Delta
        : nimble::EncodingType::Trivial;
  };
  const auto serialized =
      encodeForced(column, nimble::EncodingType::RLE, choice, true);
  for (const auto& list :
       boundaryLists(static_cast<uint32_t>(column.size()), 128)) {
    auto view =
        nimble::createEncodingView(serialized, pool_.get(), rleOptions(true));
    nimble::test::expectRangeListRead(
        *view, std::span<const uint64_t>{column.data(), column.size()}, list);
    expectSpansCoverRead(serialized, column, list);
  }
}

// A view names the bytes a read loads; a sparse read must be served from
// those bytes alone and must name far fewer than the stream holds.
TEST_F(StoredOpenIndexTest, readSpansCoverReads) {
  constexpr uint32_t kRows = 200'000;
  std::mt19937_64 rng{23};
  nimble::Vector<uint32_t> skewed{pool_.get()};
  nimble::Vector<uint32_t> wide{pool_.get()};
  for (uint32_t row = 0; row < kRows; ++row) {
    const uint32_t draw = rng() % 1000;
    skewed.push_back(draw < 600 ? draw % 2 : draw < 900 ? draw % 14 : draw);
    wide.push_back(static_cast<uint32_t>(rng() % (1u << (10 + row / 20'000))));
  }
  const auto runColumn = runs<uint32_t>(kRows, 5, 24);
  const auto lengthsAsFp = [](nimble::EncodingType parent,
                              nimble::NestedEncodingIdentifier identifier) {
    return parent == nimble::EncodingType::RLE &&
            identifier == nimble::EncodingIdentifiers::RunLength::RunLengths
        ? nimble::EncodingType::FrequencyPartition
        : nimble::EncodingType::Trivial;
  };
  struct Case {
    const char* name;
    std::string_view serialized;
    const nimble::Vector<uint32_t>* values;
  };
  const std::vector<Case> cases{
      {"FixedBitWidth",
       encodeForced(
           wide, nimble::EncodingType::FixedBitWidth, allTrivial, true),
       &wide},
      {"Trivial",
       encodeForced(wide, nimble::EncodingType::Trivial, allTrivial, true),
       &wide},
      {"BlockBitPacking",
       encodeForced(
           wide, nimble::EncodingType::BlockBitPacking, allTrivial, true),
       &wide},
      {"FOR",
       encodeForced(wide, nimble::EncodingType::FOR, allTrivial, true),
       &wide},
      {"FrequencyPartition",
       encodeForced(
           skewed, nimble::EncodingType::FrequencyPartition, allTrivial, true),
       &skewed},
      {"RLE",
       encodeForced(runColumn, nimble::EncodingType::RLE, lengthsAsFp, true),
       &runColumn},
      {"Dictionary",
       encodeForced(
           skewed, nimble::EncodingType::Dictionary, allTrivial, true),
       &skewed},
  };
  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    for (const auto& list : boundaryLists(kRows, 1'024)) {
      expectSpansCoverRead(testCase.serialized, *testCase.values, list);
    }
    // 40 rows out of 200,000.
    expectSpansCoverRead(
        testCase.serialized,
        *testCase.values,
        {{5'000, 10}, {77'777, 10}, {150'001, 10}, {199'990, 10}});
    EXPECT_LT(lastKeptBytes_, testCase.serialized.size() / 8);
  }

  // A whole column, with real nested selection.
  nimble::Vector<uint64_t> column{pool_.get()};
  uint64_t high = 0;
  for (uint32_t row = 0; row < kRows; ++row) {
    high += rng() % 5 == 0;
    const uint64_t draw = rng() % 1000;
    const uint64_t middle = draw < 700 ? draw % 2 : draw < 950 ? draw % 9 : draw;
    column.push_back((high << 40) | (middle << 20) | (rng() & 0xfff));
  }
  nimble::Encoding::Options options = rleOptions(true);
  auto tuning = nimble::subintsplit::kDefaultTuningConfig;
  tuning.selector.storedOpenIndex = true;
  const auto serialized = nimble::test::
      Encoder<nimble::SubIntSplitEncoding<uint64_t>>::encodeWithTuning(
          *buffer_,
          column,
          tuning,
          nimble::CompressionType::Uncompressed,
          options,
          /*realNestedSelection=*/true);
  for (const auto& list : boundaryLists(kRows, 1'024)) {
    expectSpansCoverRead(serialized, column, list);
  }
  // No bound on the bytes named here: a section whose encoding cannot name
  // its bytes names all of them.
  expectSpansCoverRead(
      serialized, column, {{5'000, 10}, {77'777, 10}, {199'990, 10}});
}

// With storedOpenIndexBulkPercent a hinted range list is decoded in one pass
// over the groups it covers. Reads must match with the hint given on a fresh
// view, on a view some groups of which are already filled, and for a list
// the threshold leaves to the group-by-group path.
TEST_F(StoredOpenIndexTest, bulkFillMatchesGroupFill) {
  constexpr uint32_t kRows = 150'000;
  std::mt19937_64 rng{31};
  nimble::Vector<uint64_t> skewed{pool_.get()};
  nimble::Vector<uint64_t> mostlyOne{pool_.get()};
  nimble::Vector<uint64_t> rising{pool_.get()};
  nimble::Vector<uint64_t> runColumn{pool_.get()};
  uint64_t value = 9;
  uint64_t runValue = 3;
  for (uint32_t row = 0; row < kRows; ++row) {
    const uint64_t draw = rng() % 1000;
    skewed.push_back(draw < 600 ? draw % 2 : draw < 900 ? draw % 14 : draw);
    mostlyOne.push_back(draw < 850 ? 1 : draw);
    value = draw == 999 ? value / 2 : value + draw % 40;
    rising.push_back(value);
    if (draw < 300) {
      runValue += 1 + draw % 9;
    }
    runColumn.push_back(runValue);
  }
  const auto rleNested = [](nimble::EncodingType parent,
                            nimble::NestedEncodingIdentifier identifier) {
    if (parent != nimble::EncodingType::RLE) {
      return nimble::EncodingType::Trivial;
    }
    return identifier == nimble::EncodingIdentifiers::RunLength::RunLengths
        ? nimble::EncodingType::FrequencyPartition
        : identifier == nimble::EncodingIdentifiers::RunLength::RunValues
        ? nimble::EncodingType::Delta
        : nimble::EncodingType::Trivial;
  };
  auto tuning = nimble::subintsplit::kDefaultTuningConfig;
  tuning.selector.storedOpenIndex = true;
  nimble::Vector<uint64_t> column{pool_.get()};
  for (uint32_t row = 0; row < kRows; ++row) {
    column.push_back(
        (runColumn[row] << 40) | (skewed[row] << 20) | (rng() & 0xfff));
  }
  struct Case {
    const char* name;
    std::string_view serialized;
    const nimble::Vector<uint64_t>* values;
  };
  const std::vector<Case> cases{
      {"FrequencyPartition",
       encodeForced(
           skewed, nimble::EncodingType::FrequencyPartition, allTrivial, true),
       &skewed},
      {"MainlyConstant",
       encodeForced(
           mostlyOne, nimble::EncodingType::MainlyConstant, allTrivial, true),
       &mostlyOne},
      {"Delta",
       encodeForced(rising, nimble::EncodingType::Delta, allTrivial, true),
       &rising},
      {"RLE",
       encodeForced(runColumn, nimble::EncodingType::RLE, rleNested, true),
       &runColumn},
      {"SubIntSplit",
       nimble::test::Encoder<nimble::SubIntSplitEncoding<uint64_t>>::
           encodeWithTuning(
               *buffer_,
               column,
               tuning,
               nimble::CompressionType::Uncompressed,
               rleOptions(true),
               /*realNestedSelection=*/true),
       &column},
  };
  auto options = rleOptions(true);
  for (const auto& testCase : cases) {
    for (const uint8_t percent : {1, 50}) {
      SCOPED_TRACE(fmt::format("{} percent={}", testCase.name, percent));
      options.storedOpenIndexBulkPercent = percent;
      const std::span<const uint64_t> rows{
          testCase.values->data(), testCase.values->size()};
      for (const uint32_t stride : {64u, 512u, 1'024u}) {
        for (const auto& list : boundaryLists(kRows, stride)) {
          std::vector<nimble::RowRange> ranges;
          uint64_t totalRows = 0;
          for (const auto& [offset, length] : list) {
            ranges.emplace_back(offset, offset + length);
            totalRows += length;
          }
          for (const bool prefill : {false, true}) {
            auto view =
                nimble::detail::createTypedEncodingViewOrMaterialized<uint64_t>(
                    testCase.serialized, pool_.get(), options);
            if (prefill) {
              nimble::test::expectRangeListRead(
                  *view, rows, {{kRows / 3, 2'000}, {kRows - 700, 700}});
            }
            view->willReadRanges(ranges, totalRows);
            nimble::test::expectRangeListRead(*view, rows, list);
            // A second hint for the same list finds the span decoded.
            view->willReadRanges(ranges, totalRows);
            nimble::test::expectRangeListRead(*view, rows, list);
          }
        }
      }
    }
  }
}

// A dense range list read through viewDenseListSpanDecode decodes its
// covering span once; it must return what the group-by-group read returns,
// with and without a stored index and the bulk switch.
TEST_F(StoredOpenIndexTest, denseListSpanDecodeMatches) {
  constexpr uint32_t kRows = 120'000;
  std::mt19937_64 rng{41};
  nimble::Vector<uint64_t> column{pool_.get()};
  uint64_t high = 0;
  for (uint32_t row = 0; row < kRows; ++row) {
    high += rng() % 4 == 0;
    const uint64_t draw = rng() % 1000;
    const uint64_t middle = draw < 700 ? draw % 2 : draw < 950 ? draw % 9 : draw;
    column.push_back((high << 40) | (middle << 20) | (rng() & 0xfff));
  }
  const std::span<const uint64_t> rows{column.data(), column.size()};
  // Two rows of every six, from a ragged start to a ragged end; and a list
  // too sparse for the span decode.
  std::vector<std::pair<uint32_t, uint32_t>> dense;
  for (uint32_t at = 1'237; at + 2 < kRows - 911; at += 6) {
    dense.emplace_back(at, 2);
  }
  std::vector<std::pair<uint32_t, uint32_t>> sparse;
  for (uint32_t at = 5; at + 2 < kRows; at += 700) {
    sparse.emplace_back(at, 2);
  }
  for (const bool storedOpenIndex : {false, true}) {
    nimble::Encoding::Options options;
    options.storedOpenIndex = storedOpenIndex;
    auto tuning = nimble::subintsplit::kDefaultTuningConfig;
    tuning.selector.storedOpenIndex = storedOpenIndex;
    const auto serialized = nimble::test::
        Encoder<nimble::SubIntSplitEncoding<uint64_t>>::encodeWithTuning(
            *buffer_,
            column,
            tuning,
            nimble::CompressionType::Uncompressed,
            options,
            /*realNestedSelection=*/true);
    for (const uint8_t bulkPercent : {0, 50}) {
      SCOPED_TRACE(fmt::format(
          "storedOpenIndex={} bulkPercent={}", storedOpenIndex, bulkPercent));
      options.viewDenseListSpanDecode = true;
      options.storedOpenIndexBulkPercent = bulkPercent;
      for (const auto* list : {&dense, &sparse}) {
        auto view = nimble::createEncodingView(serialized, pool_.get(), options);
        nimble::test::expectRangeListRead(*view, rows, *list);
        nimble::test::expectRangeListRead(*view, rows, *list);
      }
    }
  }
}

// Reads in windows with read-ahead (viewReadWindowRows) must return what the
// unwindowed read returns: range lists that cross window boundaries, a list
// inside one window, and whole-range reads, with and without a stored index
// and the bulk switch.
TEST_F(StoredOpenIndexTest, windowedReadsMatch) {
  constexpr uint32_t kRows = 120'000;
  std::mt19937_64 rng{43};
  nimble::Vector<uint64_t> column{pool_.get()};
  uint64_t high = 0;
  for (uint32_t row = 0; row < kRows; ++row) {
    high += rng() % 4 == 0;
    const uint64_t draw = rng() % 1000;
    const uint64_t middle = draw < 700 ? draw % 2 : draw < 950 ? draw % 9 : draw;
    column.push_back((high << 40) | (middle << 20) | (rng() & 0xfff));
  }
  const std::span<const uint64_t> rows{column.data(), column.size()};
  std::vector<std::pair<uint32_t, uint32_t>> dense;
  for (uint32_t at = 1'237; at + 2 < kRows - 911; at += 6) {
    dense.emplace_back(at, 2);
  }
  std::vector<std::pair<uint32_t, uint32_t>> sparse;
  for (uint32_t at = 5; at + 2 < kRows; at += 700) {
    sparse.emplace_back(at, 2);
  }
  std::vector<std::pair<uint32_t, uint32_t>> longRuns;
  for (uint32_t at = 333; at + 5'000 < kRows; at += 9'000) {
    longRuns.emplace_back(at, 5'000);
  }
  std::vector<std::pair<uint32_t, uint32_t>> inside{{70'001, 3}, {70'010, 40}};
  for (const int mode : {0, 1, 2}) {
    // 0: no stored index; 1: stored index; 2: stored index, packed tags.
    const bool storedOpenIndex = mode != 0;
    nimble::Encoding::Options options;
    options.storedOpenIndex = storedOpenIndex;
    options.frequencyPartitionPackedTagsMaxExtraBits = mode == 2 ? 64.0f : -1.0f;
    auto tuning = nimble::subintsplit::kDefaultTuningConfig;
    tuning.selector.storedOpenIndex = storedOpenIndex;
    const auto serialized = nimble::test::
        Encoder<nimble::SubIntSplitEncoding<uint64_t>>::encodeWithTuning(
            *buffer_,
            column,
            tuning,
            nimble::CompressionType::Uncompressed,
            options,
            /*realNestedSelection=*/true);
    {
      // The cursor decodes the same column, and packed tags are present
      // exactly when asked for.
      auto encoding = nimble::EncodingFactory().create(
          *pool_, serialized, nullptr, options);
      std::vector<uint64_t> decoded(kRows);
      encoding->materialize(kRows, decoded.data());
      EXPECT_TRUE(std::equal(decoded.begin(), decoded.end(), rows.begin()));
      const auto described = encoding->debugString(0);
      EXPECT_EQ(described.find("tags=Packed") != std::string::npos, mode == 2)
          << described;
    }
    for (const uint8_t bulkPercent : {0, 50}) {
      for (const uint32_t window : {0u, 1'000u, 4'096u, 65'536u}) {
        for (const uint32_t ahead : {1u, 3u}) {
          SCOPED_TRACE(fmt::format(
              "mode={} bulkPercent={} window={} ahead={}",
              mode,
              bulkPercent,
              window,
              ahead));
          options.viewDenseListSpanDecode = true;
          options.storedOpenIndexBulkPercent = bulkPercent;
          options.viewReadWindowRows = window;
          options.viewReadAheadWindows = ahead;
          for (const auto* list : {&dense, &sparse, &longRuns, &inside}) {
            auto view =
                nimble::createEncodingView(serialized, pool_.get(), options);
            nimble::test::expectRangeListRead(*view, rows, *list);
            nimble::test::expectRangeListRead(*view, rows, *list);
          }
          auto view =
              nimble::createEncodingView(serialized, pool_.get(), options);
          std::vector<uint64_t> out(kRows);
          view->read(0, kRows, out.data());
          EXPECT_TRUE(std::equal(out.begin(), out.end(), rows.begin()));
          std::vector<uint64_t> part(50'000);
          view->read(12'345, 50'000, part.data());
          EXPECT_TRUE(std::equal(part.begin(), part.end(), rows.begin() + 12'345));
        }
      }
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
