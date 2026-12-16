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

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <folly/CPortability.h>

#include "velox/common/memory/RawVector.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/RLEEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"
#include "velox/dwio/nimble/encodings/views/MaterializedEncodingView.h"

namespace facebook::nimble {

template <typename T>
class RLEEncodingView final : public TypedEncodingView<T> {
 public:
  using physicalType = typename TypedEncodingView<T>::physicalType;

  RLEEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : TypedEncodingView<T>{data, pool, options},
        runEnds_{this->template getVectorBuffer<uint32_t>()} {
    NIMBLE_CHECK_EQ(this->encodingType_, EncodingType::RLE);
    const auto payload = rle::readPayload(data.data() + this->dataOffset_);
    auto noStringBufferFactory = [](uint32_t) -> void* { return nullptr; };
    if (!payload.runStarts.empty()) {
      openFromRunStarts(payload, options);
    } else {
      auto runLengths = EncodingFactory().create(
          *this->pool_, payload.runLengths, noStringBufferFactory, options);
      NIMBLE_CHECK_NOT_NULL(runLengths);
      runEnds_.resize(runLengths->rowCount());
      runLengths->materialize(runLengths->rowCount(), runEnds_.data());
      uint32_t end = 0;
      for (auto& runEnd : runEnds_) {
        end += runEnd;
        runEnd = end;
      }
      NIMBLE_CHECK_EQ(end, this->rowCount_);
    }

    const char* pos = payload.values;
    // Run values are one per run and read through their view; a stream
    // without one (Delta, Varint) is decoded once here rather than failing
    // this view, which would decode the whole stream instead.
    values_ = detail::createTypedEncodingViewOrMaterialized<runValueType>(
        {pos, static_cast<size_t>(data.data() + data.size() - pos)},
        this->pool_,
        options);
    NIMBLE_CHECK_NOT_NULL(values_);
  }

  ~RLEEncodingView() override {
    this->releaseVectorBuffer(runEnds_);
  }

  /// Whether the view opened from a stored run-start directory, decoding run
  /// lengths only for the runs a read touches.
  bool opensLazily() const {
    return lazy_;
  }

  void appendReadSpans(
      std::span<const RowRange> ranges,
      std::vector<EncodingView::ByteSpan>& spans) const final {
    if (!lazy_) {
      TypedEncodingView<T>::appendReadSpans(ranges, spans);
      return;
    }
    // The run-start directory names the groups of runs a range needs; the
    // lengths and values of those runs are what the read loads.
    std::vector<RowRange> runRanges;
    for (const auto& range : ranges) {
      if (range.numRows() == 0) {
        continue;
      }
      detail::appendMerged(
          runRanges,
          groupOf(range.startRow) * kGroupRuns,
          std::min(runCount_, (groupOf(range.endRow - 1) + 1) * kGroupRuns));
    }
    lengths_->appendReadSpans(runRanges, spans);
    values_->appendReadSpans(runRanges, spans);
  }

 private:
  // --- Open from a stored run-start directory ---
  //
  // The directory gives the first row of every rle::kRunStartStride-th run.
  // It is decoded on open (one entry per 64 runs); runEnds_ is sized for
  // every run but left unwritten. A read finds its rows' groups of 64 runs
  // in the directory and fills their run ends from the run-lengths view the
  // first time each is touched; later reads find them filled.

  static constexpr uint32_t kGroupRuns = rle::kRunStartStride;
  static constexpr uint32_t kFillStripes = 16;

  void openFromRunStarts(
      const rle::Payload& payload,
      const Encoding::Options& options) {
    lengths_ = detail::createTypedEncodingViewOrMaterialized<uint32_t>(
        payload.runLengths, this->pool_, options);
    NIMBLE_CHECK_NOT_NULL(lengths_);
    runCount_ = lengths_->rowCount();
    const uint32_t groups = (runCount_ + kGroupRuns - 1) / kGroupRuns;
    auto noStringBufferFactory = [](uint32_t) -> void* { return nullptr; };
    auto runStarts = EncodingFactory().create(
        *this->pool_, payload.runStarts, noStringBufferFactory, options);
    NIMBLE_CHECK_NOT_NULL(runStarts);
    NIMBLE_CHECK_EQ(runStarts->rowCount(), groups);
    // groupStarts_[g] is the first row of group g, with rowCount_ at the end.
    groupStarts_.resize(groups + 1);
    groupStarts_[0] = 0;
    runStarts->materialize(groups, groupStarts_.data() + 1);
    for (uint32_t group = 1; group <= groups; ++group) {
      groupStarts_[group] += groupStarts_[group - 1];
    }
    NIMBLE_CHECK_EQ(groupStarts_[groups], this->rowCount_);
    runEnds_.resize(runCount_);
    EncodingView::adviseHugePages(
        runEnds_.data(), static_cast<size_t>(runCount_) * sizeof(uint32_t));
    filled_ = std::make_unique<std::atomic<uint8_t>[]>(groups);
    for (uint32_t group = 0; group < groups; ++group) {
      filled_[group].store(0, std::memory_order_relaxed);
    }
    lazy_ = true;
  }

  // The group of runs holding `row`.
  uint32_t groupOf(uint32_t row) const {
    return static_cast<uint32_t>(
               std::upper_bound(
                   groupStarts_.begin() + 1, groupStarts_.end(), row) -
               groupStarts_.begin()) -
        1;
  }

  void ensureGroup(uint32_t group) const {
    if (FOLLY_UNLIKELY(
            filled_[group].load(std::memory_order_acquire) == 0)) {
      fillGroup(group);
    }
  }

  FOLLY_NOINLINE void fillGroup(uint32_t group) const {
    std::lock_guard<std::mutex> lock{fillMutexes_[group % kFillStripes]};
    if (filled_[group].load(std::memory_order_relaxed) != 0) {
      return;
    }
    const uint32_t first = group * kGroupRuns;
    const uint32_t count = std::min(kGroupRuns, runCount_ - first);
    std::array<uint32_t, kGroupRuns> lengths;
    lengths_->read(first, count, lengths.data());
    uint32_t end = groupStarts_[group];
    uint32_t* const runEnds = const_cast<uint32_t*>(runEnds_.data()) + first;
    for (uint32_t i = 0; i < count; ++i) {
      end += lengths[i];
      runEnds[i] = end;
    }
    NIMBLE_CHECK_EQ(end, groupStarts_[group + 1]);
    filled_[group].store(1, std::memory_order_release);
  }

  // Decodes run ends for groups [first, last] in one pass over the run
  // lengths, skipping groups already filled.
  FOLLY_NOINLINE void bulkFill(uint32_t first, uint32_t last) const {
    constexpr uint32_t kPassGroups = 256;
    detail::AllStripesLock<kFillStripes> lock{fillMutexes_};
    thread_local std::vector<uint32_t> lengths;
    lengths.resize(static_cast<size_t>(kPassGroups) * kGroupRuns);
    uint32_t* const runEnds = const_cast<uint32_t*>(runEnds_.data());
    for (uint32_t group = first; group <= last;) {
      if (filled_[group].load(std::memory_order_relaxed) != 0) {
        ++group;
        continue;
      }
      uint32_t stop = group + 1;
      while (stop <= last && stop - group < kPassGroups &&
             filled_[stop].load(std::memory_order_relaxed) == 0) {
        ++stop;
      }
      const uint32_t firstRun = group * kGroupRuns;
      const uint32_t numRuns =
          std::min(runCount_, stop * kGroupRuns) - firstRun;
      lengths_->read(firstRun, numRuns, lengths.data());
      uint32_t end = groupStarts_[group];
      for (uint32_t i = 0; i < numRuns; ++i) {
        end += lengths[i];
        runEnds[firstRun + i] = end;
      }
      NIMBLE_CHECK_EQ(end, groupStarts_[stop]);
      for (; group < stop; ++group) {
        filled_[group].store(1, std::memory_order_release);
      }
    }
    bulkSpan_.add(first, last);
  }

  void willReadRanges(std::span<const RowRange> ranges, uint64_t totalRows)
      const final {
    const uint32_t percent = this->options_.storedOpenIndexBulkPercent;
    if (!lazy_ || percent == 0 || ranges.empty() || totalRows == 0 ||
        ranges.back().endRow == 0) {
      return;
    }
    const uint32_t numGroups = static_cast<uint32_t>(groupStarts_.size()) - 1;
    const uint32_t first = groupOf(ranges.front().startRow);
    const uint32_t last = groupOf(ranges.back().endRow - 1);
    if (bulkSpan_.covers(first, last) ||
        !detail::touchesGroupFraction(
            ranges.size(),
            totalRows,
            static_cast<double>(this->rowCount_) / numGroups,
            first,
            last,
            numGroups,
            percent,
            this->options_.viewReadWindowRows != 0)) {
      return;
    }
    // The nested streams are about to be read over the same runs.
    const RowRange runs{
        first * kGroupRuns, std::min(runCount_, (last + 1) * kGroupRuns)};
    lengths_->willReadRanges({&runs, 1}, runs.numRows());
    values_->willReadRanges({&runs, 1}, runs.numRows());
    bulkFill(first, last);
  }

  // Fills every group with a run in [offset, offset + length) and returns the
  // run holding `offset`. The groups are adjacent in runEnds_, so the caller
  // walks them as it would the whole table.
  const uint32_t* ensureRows(uint32_t offset, uint32_t length) const {
    const uint32_t first = groupOf(offset);
    ensureGroup(first);
    const uint64_t end = static_cast<uint64_t>(offset) + length;
    for (uint32_t group = first; groupStarts_[group + 1] < end;) {
      ensureGroup(++group);
    }
    return runIn(first, offset);
  }

  // The run of filled group `group` holding `row`.
  const uint32_t* runIn(uint32_t group, uint32_t row) const {
    const uint32_t* const begin = runEnds_.data() + group * kGroupRuns;
    const uint32_t* const end =
        runEnds_.data() + std::min(runCount_, (group + 1) * kGroupRuns);
    return std::upper_bound(begin, end, row);
  }

  T readTypedAt(uint32_t index) const final {
    NIMBLE_CHECK_LT(index, this->rowCount_);
    const uint32_t* it;
    if (lazy_) {
      it = ensureRows(index, 1);
    } else {
      it = std::upper_bound(runEnds_.begin(), runEnds_.end(), index);
      NIMBLE_CHECK(it != runEnds_.end());
    }
    const auto runIndex = static_cast<uint32_t>(it - runEnds_.begin());
    // A run value stored as T is read typed, which skips the type-erased
    // readAt(index, void*) hop on every point read.
    if constexpr (std::is_same_v<runValueType, T>) {
      return values_->readAt(runIndex);
    } else {
      physicalType value;
      values_->readAt(runIndex, &value);
      return detail::castFromPhysicalType<T>(value);
    }
  }

  void readPhysical(uint32_t offset, uint32_t length, physicalType* output)
      const final {
    this->checkReadRange(offset, length);
    if (length == 0) {
      return;
    }
    const uint32_t* it;
    if (lazy_) {
      it = ensureRows(offset, length);
    } else {
      it = std::upper_bound(runEnds_.begin(), runEnds_.end(), offset);
      NIMBLE_CHECK(it != runEnds_.end());
    }

    // Reading run values in bulk replaces one virtual call per run with one
    // for the whole read, which only pays off when runs are short (so the
    // per-run dispatch dominates) and the read is long enough to amortise the
    // extra binary search this path needs to locate the last run. The length
    // gate also accepts an absolute row count rather than only a fraction of
    // the stream, since callers that read fixed-size batches regardless of
    // stream size would otherwise stay off this path on large streams.
    if ((length >= kMinBulkRunValueLength ||
         length * kBulkRunValueDenominator >=
             this->rowCount_ * kBulkRunValueNumerator) &&
        runEnds_.size() * kMaxAverageRunLength >= this->rowCount_) {
      readRunsInBulk(
          offset, length, static_cast<uint32_t>(it - runEnds_.begin()), output);
      return;
    }

    uint32_t outputOffset{0};
    while (outputOffset < length) {
      const auto runIndex = static_cast<uint32_t>(it - runEnds_.begin());
      const auto count = std::min(length - outputOffset, *it - offset);
      physicalType value;
      values_->readAt(runIndex, &value);
      std::fill(output + outputOffset, output + outputOffset + count, value);
      outputOffset += count;
      offset += count;
      ++it;
    }
  }

  // Answers a whole range list from one forward walk of the run ends, rather
  // than a fresh binary search per range: worthwhile when a stream has many
  // runs and ranges arrive roughly ascending, each starting close to where
  // the last ended, which is the case for a caller that sorts indices before
  // reading. Ascending order is not guaranteed by the interface, so a range
  // starting before the previous one ended falls back to a binary search.
  void readPhysicalRanges(
      std::span<const RowRange> ranges,
      physicalType* output) const final {
    if (lazy_) {
      readPhysicalRangesLazy(ranges, output);
      return;
    }
    const uint32_t* const first = runEnds_.data();
    const uint32_t* const last = first + runEnds_.size();
    const uint32_t* run = first;
    // One past the highest row the cursor is known to be correct for.
    uint64_t walked = 0;
    for (const auto& range : ranges) {
      const uint32_t offset = range.startRow;
      const uint32_t length = range.numRows();
      if (length == 0) {
        continue;
      }
      // Long enough to amortise its own search, and readPhysical() has a
      // vectorised run fill this walk does not; the cursor stays where it
      // was, which is still behind this range and so still correct for the
      // next one.
      if (length >= kMinBulkRunValueLength) {
        readPhysical(offset, length, output);
        walked = static_cast<uint64_t>(offset) + length;
        output += length;
        continue;
      }
      this->checkReadRange(offset, length);
      run = offset >= walked ? advanceToRun(run, last, offset)
                             : std::upper_bound(first, last, offset);
      NIMBLE_CHECK(run != last);
      uint32_t produced = 0;
      uint32_t row = offset;
      while (produced < length) {
        const auto runIndex = static_cast<uint32_t>(run - first);
        const uint32_t count = std::min(length - produced, *run - row);
        physicalType value;
        values_->readAt(runIndex, &value);
        std::fill(output + produced, output + produced + count, value);
        produced += count;
        row += count;
        if (row == *run) {
          ++run;
        }
      }
      // Either the loop stopped inside a run, leaving *run > row, or it
      // exhausted one and stepped to the next, whose end is above row as
      // well. Both make the cursor correct for any later range starting at
      // `row` or beyond.
      walked = row;
      output += length;
    }
  }

  // readPhysicalRanges() over a view opened from a run-start directory: each
  // range fills the groups it touches. A range starting in the group the
  // last one ended in skips the directory search.
  void readPhysicalRangesLazy(
      std::span<const RowRange> ranges,
      physicalType* output) const {
    const uint32_t* const first = runEnds_.data();
    // The group the previous range ended in, when `known`.
    uint32_t group = 0;
    bool known = false;
    for (const auto& range : ranges) {
      const uint32_t offset = range.startRow;
      const uint32_t length = range.numRows();
      if (length == 0) {
        continue;
      }
      if (length >= kMinBulkRunValueLength) {
        readPhysical(offset, length, output);
        known = false;
        output += length;
        continue;
      }
      this->checkReadRange(offset, length);
      if (!known || offset < groupStarts_[group] ||
          offset >= groupStarts_[group + 1]) {
        group = groupOf(offset);
        ensureGroup(group);
        known = true;
      }
      const uint32_t* run = runIn(group, offset);
      uint32_t produced = 0;
      uint32_t row = offset;
      while (produced < length) {
        if (row == groupStarts_[group + 1]) {
          ensureGroup(++group);
        }
        const auto runIndex = static_cast<uint32_t>(run - first);
        const uint32_t count = std::min(length - produced, *run - row);
        physicalType value;
        values_->readAt(runIndex, &value);
        std::fill(output + produced, output + produced + count, value);
        produced += count;
        row += count;
        if (row == *run) {
          ++run;
        }
      }
      if (row == this->rowCount_) {
        known = false;
      } else if (row == groupStarts_[group + 1]) {
        // Ended on a group boundary: the next group may be unfilled.
        known = false;
      }
      output += length;
    }
  }

  // First run end above `row`, searched forward from `run` in O(log gap)
  // rather than O(log runCount), so a nearby step avoids the cache misses a
  // fresh binary search over the whole table would pay.
  static const uint32_t*
  advanceToRun(const uint32_t* run, const uint32_t* last, uint32_t row) {
    if (run == last || *run > row) {
      return run;
    }
    size_t step = 1;
    const uint32_t* below = run;
    const uint32_t* above = below + 1;
    while (above < last && *above <= row) {
      below = above;
      step *= 2;
      above = static_cast<size_t>(last - below) > step ? below + step : last;
    }
    return std::upper_bound(below + 1, above, row);
  }

  // Kept out of line so that readPhysical()'s common path is unaffected by
  // this code's presence; only a call that actually takes this branch pays
  // for it.
  FOLLY_NOINLINE void readRunsInBulk(
      uint32_t offset,
      uint32_t length,
      uint32_t firstRun,
      physicalType* output) const {
    // In a view opened lazily the caller has filled every group of the read.
    const uint32_t* lastIt;
    if (lazy_) {
      lastIt = runIn(groupOf(offset + length - 1), offset + length - 1);
    } else {
      lastIt = std::upper_bound(
          runEnds_.begin(), runEnds_.end(), offset + length - 1);
      NIMBLE_CHECK(lastIt != runEnds_.end());
    }
    const auto runCount =
        static_cast<uint32_t>(lastIt - runEnds_.begin()) - firstRun + 1;

    // Held per thread rather than allocated per call: bulk reads repeat once
    // per batch, and a view is read concurrently.
    thread_local velox::raw_vector<physicalType> runValues;
    runValues.resize(runCount);
    values_->read(firstRun, runCount, runValues.data());

    // std::fill's vectorised body is guarded on the element count, which
    // mispredicts badly when runs are short, as they are on the streams this
    // path targets. Storing a fixed width unconditionally and advancing by
    // the run length avoids that branch; a short run overshoots into the next
    // run's output, which the next store overwrites, and the loop below stops
    // early enough that the overshoot never leaves the caller's buffer.
    constexpr uint32_t kLanes = 32 / sizeof(physicalType);

    uint32_t outputOffset{0};
    uint32_t run{0};
    while (outputOffset + kLanes <= length) {
      const uint32_t count =
          std::min(length - outputOffset, runEnds_[firstRun + run] - offset);
      physicalType* out = output + outputOffset;
      const physicalType value = runValues[run];
      // Fixed trip count, so this compiles to stores with no guard on it.
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        out[lane] = value;
      }
      if (count > kLanes) {
        std::fill(out + kLanes, out + count, value);
      }
      outputOffset += count;
      offset += count;
      ++run;
    }

    // Within one store of the end, where overshooting would write past the
    // caller's buffer.
    while (outputOffset < length) {
      const uint32_t count =
          std::min(length - outputOffset, runEnds_[firstRun + run] - offset);
      std::fill(
          output + outputOffset, output + outputOffset + count, runValues[run]);
      outputOffset += count;
      offset += count;
      ++run;
    }
  }

  // Fraction of the stream a read must cover before the bulk run-value read
  // is worth its extra binary search.
  static constexpr uint32_t kBulkRunValueNumerator = 1;
  static constexpr uint32_t kBulkRunValueDenominator = 2;

  // Rows at or above which a read takes the bulk run-value path regardless of
  // the stream's size, so a caller reading in fixed-size batches still
  // qualifies.
  static constexpr uint32_t kMinBulkRunValueLength = 512;

  // Longest average run length for which the bulk run-value read still pays
  // off; streams with longer runs skip it.
  static constexpr uint32_t kMaxAverageRunLength = 32;
  // RLE serializes floating run values with their logical type and all other
  // run values with their physical type.
  using runValueType =
      std::conditional_t<isFloatingPointType<T>(), T, physicalType>;

  Vector<uint32_t> runEnds_;
  std::unique_ptr<TypedEncodingView<runValueType>> values_;

  // Set when opened from a run-start directory.
  bool lazy_{false};
  uint32_t runCount_{0};
  std::vector<uint32_t> groupStarts_;
  std::unique_ptr<TypedEncodingView<uint32_t>> lengths_;
  std::unique_ptr<std::atomic<uint8_t>[]> filled_;
  mutable std::array<std::mutex, kFillStripes> fillMutexes_;
  mutable detail::BulkSpan bulkSpan_;
};

template <>
class RLEEncodingView<bool> final : public TypedEncodingView<bool> {
 public:
  RLEEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : TypedEncodingView<bool>{data, pool, options},
        runEnds_{this->template getVectorBuffer<uint32_t>()} {
    NIMBLE_CHECK_EQ(this->encodingType_, EncodingType::RLE);
    const char* pos = data.data() + this->dataOffset_;
    const auto runLengthsSize = encoding::readUint32(pos);
    auto noStringBufferFactory = [](uint32_t) -> void* { return nullptr; };
    auto runLengths = EncodingFactory().create(
        *this->pool_, {pos, runLengthsSize}, noStringBufferFactory, options);
    NIMBLE_CHECK_NOT_NULL(runLengths);
    runEnds_.resize(runLengths->rowCount());
    runLengths->materialize(runLengths->rowCount(), runEnds_.data());
    uint32_t end = 0;
    for (auto& runEnd : runEnds_) {
      end += runEnd;
      runEnd = end;
    }
    NIMBLE_CHECK_EQ(end, this->rowCount_);

    pos += runLengthsSize;
    NIMBLE_CHECK_EQ(pos + sizeof(bool), data.data() + data.size());
    initialValue_ = *reinterpret_cast<const bool*>(pos);
  }

  ~RLEEncodingView() override {
    this->releaseVectorBuffer(runEnds_);
  }

 private:
  bool readTypedAt(uint32_t index) const final {
    NIMBLE_CHECK_LT(index, this->rowCount_);
    const auto it = std::upper_bound(runEnds_.begin(), runEnds_.end(), index);
    NIMBLE_CHECK(it != runEnds_.end());
    const auto runIndex = static_cast<uint32_t>(it - runEnds_.begin());
    return runIndex % 2 == 0 ? initialValue_ : !initialValue_;
  }

  void readPhysical(uint32_t offset, uint32_t length, bool* output)
      const final {
    this->checkReadRange(offset, length);
    if (length == 0) {
      return;
    }
    auto it = std::upper_bound(runEnds_.begin(), runEnds_.end(), offset);
    NIMBLE_CHECK(it != runEnds_.end());
    uint32_t outputOffset{0};
    while (outputOffset < length) {
      const auto runIndex = static_cast<uint32_t>(it - runEnds_.begin());
      const auto runEnd = *it;
      const auto count = std::min(length - outputOffset, runEnd - offset);
      std::fill(
          output + outputOffset,
          output + outputOffset + count,
          runIndex % 2 == 0 ? initialValue_ : !initialValue_);
      outputOffset += count;
      offset += count;
      ++it;
    }
  }

  Vector<uint32_t> runEnds_;
  bool initialValue_;
};

} // namespace facebook::nimble
