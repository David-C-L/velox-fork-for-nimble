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
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <type_traits>
#include <vector>

#include <folly/CPortability.h>

#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/DeltaEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"
#include "velox/dwio/nimble/encodings/views/MaterializedEncodingView.h"

namespace facebook::nimble {

/// Positional view over a Delta stream that stores checkpoints (see
/// Encoding::Options::storedOpenIndex).
///
/// The checkpoints give the value of every delta::kCheckpointStride-th row
/// and the restatements up to it. They are decoded on open; the deltas,
/// restatements and flags stay nested views. A read decodes the groups of
/// kCheckpointStride rows it touches, each from its checkpoint, the first
/// time each is touched, and keeps them; later reads find them decoded.
template <typename T>
class DeltaEncodingView final : public TypedEncodingView<T> {
 public:
  using physicalType = typename TypedEncodingView<T>::physicalType;

  DeltaEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : TypedEncodingView<T>{data, pool, options},
        values_{this->template getVectorBuffer<physicalType>()} {
    NIMBLE_CHECK_EQ(this->encodingType_, EncodingType::Delta);
    const auto payload = delta::readPayload(
        data.data() + this->dataOffset_, data.data() + data.size());
    NIMBLE_CHECK(
        !payload.checkpointValues.empty(),
        "DeltaEncodingView needs stored checkpoints.");
    const uint32_t rowCount = this->rowCount_;
    numGroups_ = (rowCount + kGroupRows - 1) / kGroupRows;

    auto noStringBufferFactory = [](uint32_t) -> void* { return nullptr; };
    const EncodingFactory encodingFactory{options};
    auto values = encodingFactory.create(
        *this->pool_, payload.checkpointValues, noStringBufferFactory);
    auto counts = encodingFactory.create(
        *this->pool_, payload.checkpointRestatements, noStringBufferFactory);
    NIMBLE_CHECK_EQ(values->rowCount(), numGroups_);
    NIMBLE_CHECK_EQ(counts->rowCount(), numGroups_);
    checkpointValues_.resize(numGroups_);
    values->materialize(numGroups_, checkpointValues_.data());
    // One more entry holds the stream's total, for the last group's end.
    checkpointRestatements_.resize(numGroups_ + 1);
    counts->materialize(numGroups_, checkpointRestatements_.data());
    using Unsigned = std::make_unsigned_t<physicalType>;
    for (uint32_t group = 1; group < numGroups_; ++group) {
      checkpointValues_[group] = static_cast<physicalType>(
          static_cast<Unsigned>(checkpointValues_[group]) +
          static_cast<Unsigned>(checkpointValues_[group - 1]));
      checkpointRestatements_[group] += checkpointRestatements_[group - 1];
    }

    deltas_ = detail::createTypedEncodingViewOrMaterialized<physicalType>(
        payload.deltas, this->pool_, options);
    restatements_ =
        detail::createTypedEncodingViewOrMaterialized<physicalType>(
            payload.restatements, this->pool_, options);
    isRestatements_ = detail::createTypedEncodingViewOrMaterialized<bool>(
        payload.isRestatements, this->pool_, options);
    NIMBLE_CHECK_EQ(isRestatements_->rowCount(), rowCount);
    checkpointRestatements_[numGroups_] = restatements_->rowCount();
    NIMBLE_CHECK_EQ(
        deltas_->rowCount() + restatements_->rowCount(), rowCount);

    values_.resize(rowCount);
    EncodingView::adviseHugePages(
        values_.data(), static_cast<size_t>(rowCount) * sizeof(physicalType));
    filled_ = std::make_unique<std::atomic<uint8_t>[]>(numGroups_);
    for (uint32_t group = 0; group < numGroups_; ++group) {
      filled_[group].store(0, std::memory_order_relaxed);
    }
  }

  ~DeltaEncodingView() override {
    this->releaseVectorBuffer(values_);
  }

  void appendReadSpans(
      std::span<const RowRange> ranges,
      std::vector<EncodingView::ByteSpan>& spans) const final {
    // Whole groups: their flags, and the deltas and restatements between the
    // groups' checkpoints.
    std::vector<RowRange> flagRanges;
    std::vector<RowRange> deltaRanges;
    std::vector<RowRange> restatementRanges;
    for (const auto& range : ranges) {
      if (range.numRows() == 0) {
        continue;
      }
      const uint32_t first = range.startRow / kGroupRows;
      const uint32_t last = (range.endRow - 1) / kGroupRows;
      detail::appendMerged(
          flagRanges,
          first * kGroupRows,
          std::min(this->rowCount_, (last + 1) * kGroupRows));
      detail::appendMerged(
          deltaRanges, firstDelta(first), firstDelta(last + 1));
      detail::appendMerged(
          restatementRanges,
          checkpointRestatements_[first],
          checkpointRestatements_[last + 1]);
    }
    isRestatements_->appendReadSpans(flagRanges, spans);
    deltas_->appendReadSpans(deltaRanges, spans);
    restatements_->appendReadSpans(restatementRanges, spans);
  }

 private:
  static constexpr uint32_t kGroupRows = delta::kCheckpointStride;
  static constexpr uint32_t kFillStripes = 16;

  // Index of the first delta after group `group`'s checkpoint row: the rows
  // up to and including that row that are not restatements. For numGroups_,
  // the number of deltas.
  uint32_t firstDelta(uint32_t group) const {
    const uint32_t rows = group == numGroups_ ? this->rowCount_
                                              : group * kGroupRows + 1;
    return rows - checkpointRestatements_[group];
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
    const uint32_t first = group * kGroupRows;
    const uint32_t count = std::min(kGroupRows, this->rowCount_ - first);
    auto* out = const_cast<physicalType*>(values_.data()) + first;
    physicalType value = checkpointValues_[group];
    out[0] = value;
    if (count > 1) {
      std::array<bool, kGroupRows> flags;
      isRestatements_->read(first + 1, count - 1, flags.data());
      uint32_t numRestatements = 0;
      for (uint32_t i = 0; i + 1 < count; ++i) {
        numRestatements += flags[i];
      }
      const uint32_t numDeltas = count - 1 - numRestatements;
      std::array<physicalType, kGroupRows> deltas;
      std::array<physicalType, kGroupRows> restatements;
      if (numDeltas > 0) {
        deltas_->read(firstDelta(group), numDeltas, deltas.data());
      }
      if (numRestatements > 0) {
        restatements_->read(
            checkpointRestatements_[group],
            numRestatements,
            restatements.data());
      }
      uint32_t nextDelta = 0;
      uint32_t nextRestatement = 0;
      for (uint32_t i = 0; i + 1 < count; ++i) {
        value = flags[i] ? restatements[nextRestatement++]
                         : static_cast<physicalType>(value + deltas[nextDelta++]);
        out[i + 1] = value;
      }
    }
    filled_[group].store(1, std::memory_order_release);
  }

  // Decodes groups [first, last] in passes over the flags, deltas and
  // restatements, skipping groups already filled.
  FOLLY_NOINLINE void bulkFill(uint32_t first, uint32_t last) const {
    constexpr uint32_t kPassGroups = 256;
    detail::AllStripesLock<kFillStripes> lock{fillMutexes_};
    const size_t passRows = static_cast<size_t>(kPassGroups) * kGroupRows;
    // Scratch kept per thread, so a pass does not allocate and zero it.
    thread_local std::unique_ptr<bool[]> flagScratch;
    if (flagScratch == nullptr) {
      flagScratch = std::make_unique_for_overwrite<bool[]>(passRows);
    }
    bool* const flags = flagScratch.get();
    thread_local std::vector<physicalType> deltas;
    thread_local std::vector<physicalType> restatements;
    deltas.resize(passRows);
    restatements.resize(passRows);
    auto* const out = const_cast<physicalType*>(values_.data());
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
      const uint32_t start = group * kGroupRows;
      const uint32_t rows = std::min(this->rowCount_, stop * kGroupRows) - start;
      physicalType value = checkpointValues_[group];
      out[start] = value;
      if (rows > 1 &&
          checkpointRestatements_[stop] == checkpointRestatements_[group]) {
        // No restatement in the pass (the checkpoints count them), so every
        // row is the one before plus a delta and the flags are not read.
        deltas_->read(firstDelta(group), rows - 1, deltas.data());
        for (uint32_t i = 0; i + 1 < rows; ++i) {
          value = static_cast<physicalType>(value + deltas[i]);
          out[start + i + 1] = value;
        }
      } else if (rows > 1) {
        isRestatements_->read(start + 1, rows - 1, flags);
        uint32_t numRestatements = 0;
        for (uint32_t i = 0; i + 1 < rows; ++i) {
          numRestatements += flags[i];
        }
        const uint32_t numDeltas = rows - 1 - numRestatements;
        if (numDeltas > 0) {
          deltas_->read(firstDelta(group), numDeltas, deltas.data());
        }
        if (numRestatements > 0) {
          restatements_->read(
              checkpointRestatements_[group],
              numRestatements,
              restatements.data());
        }
        uint32_t nextDelta = 0;
        uint32_t nextRestatement = 0;
        for (uint32_t i = 0; i + 1 < rows; ++i) {
          value = flags[i]
              ? restatements[nextRestatement++]
              : static_cast<physicalType>(value + deltas[nextDelta++]);
          out[start + i + 1] = value;
        }
      }
      for (; group < stop; ++group) {
        filled_[group].store(1, std::memory_order_release);
      }
    }
    bulkSpan_.add(first, last);
  }

  void willReadRanges(std::span<const RowRange> ranges, uint64_t totalRows)
      const final {
    const uint32_t percent = this->options_.storedOpenIndexBulkPercent;
    if (percent == 0 || ranges.empty() || totalRows == 0 ||
        ranges.back().endRow == 0) {
      return;
    }
    const uint32_t first = ranges.front().startRow / kGroupRows;
    const uint32_t last = (ranges.back().endRow - 1) / kGroupRows;
    if (bulkSpan_.covers(first, last) ||
        !detail::touchesGroupFraction(
            ranges.size(),
            totalRows,
            kGroupRows,
            first,
            last,
            numGroups_,
            percent,
            this->options_.viewReadWindowRows != 0)) {
      return;
    }
    const RowRange rows{
        first * kGroupRows, std::min(this->rowCount_, (last + 1) * kGroupRows)};
    isRestatements_->willReadRanges({&rows, 1}, rows.numRows());
    const RowRange deltas{firstDelta(first), firstDelta(last + 1)};
    if (!deltas.empty()) {
      deltas_->willReadRanges({&deltas, 1}, deltas.numRows());
    }
    const RowRange restatements{
        checkpointRestatements_[first], checkpointRestatements_[last + 1]};
    if (!restatements.empty()) {
      restatements_->willReadRanges({&restatements, 1}, restatements.numRows());
    }
    bulkFill(first, last);
  }

  T readTypedAt(uint32_t index) const final {
    NIMBLE_CHECK_LT(index, this->rowCount_);
    ensureGroup(index / kGroupRows);
    return detail::castFromPhysicalType<T>(values_[index]);
  }

  void readPhysical(uint32_t offset, uint32_t length, physicalType* output)
      const final {
    this->checkReadRange(offset, length);
    if (length == 0) {
      return;
    }
    const uint32_t last = (offset + length - 1) / kGroupRows;
    for (uint32_t group = offset / kGroupRows; group <= last; ++group) {
      ensureGroup(group);
    }
    std::memcpy(output, values_.data() + offset, length * sizeof(physicalType));
  }

  uint32_t numGroups_{0};
  // Every group's first value, and the restatements up to and including it.
  std::vector<physicalType> checkpointValues_;
  std::vector<uint32_t> checkpointRestatements_;
  std::unique_ptr<TypedEncodingView<physicalType>> deltas_;
  std::unique_ptr<TypedEncodingView<physicalType>> restatements_;
  std::unique_ptr<TypedEncodingView<bool>> isRestatements_;
  // Decoded rows, written a group at a time.
  Vector<physicalType> values_;
  std::unique_ptr<std::atomic<uint8_t>[]> filled_;
  mutable std::array<std::mutex, kFillStripes> fillMutexes_;
  mutable detail::BulkSpan bulkSpan_;
};

} // namespace facebook::nimble
