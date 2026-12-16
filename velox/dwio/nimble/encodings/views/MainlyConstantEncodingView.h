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
#include <vector>

#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/MainlyConstantEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"
#include "velox/dwio/nimble/encodings/views/MaterializedEncodingView.h"

namespace facebook::nimble {

/// Positional view over a MainlyConstant stream.
///
/// On open the isCommon stream is decoded once into a bitmap of the uncommon
/// rows (one bit per row) with a rank directory: the count of uncommon rows
/// before each 512-row block (4 bytes per 512 rows). A point read of an
/// uncommon row is that count plus a popcount over at most 8 words, then a
/// read of that rank from the nested view of the other values. A range read
/// finds its first rank once and reads the uncommon values in bulk.
template <typename T>
class MainlyConstantEncodingView final : public TypedEncodingView<T> {
 public:
  using physicalType = typename TypedEncodingView<T>::physicalType;

  MainlyConstantEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : TypedEncodingView<T>{data, pool, options},
        uncommon_{this->template getVectorBuffer<uint64_t>()},
        blockRanks_{this->template getVectorBuffer<uint32_t>()} {
    NIMBLE_CHECK_EQ(this->encodingType_, EncodingType::MainlyConstant);
    const auto payload =
        mainlyconstant::readPayload(data.data() + this->dataOffset_);
    if (!payload.uncommonCounts.empty()) {
      openFromUncommonCounts(payload, options);
    } else {
      buildRankDirectory(payload.isCommon, options);
    }

    otherValues_ = detail::createTypedEncodingViewOrMaterialized<T>(
        payload.otherValues, this->pool_, options);
    NIMBLE_CHECK_NOT_NULL(otherValues_);
    const char* pos = payload.commonValue;

    commonValue_ = encoding::read<physicalType>(pos);
    NIMBLE_CHECK_EQ(
        pos, data.data() + data.size(), "Unexpected MainlyConstant view end.");
    NIMBLE_CHECK_EQ(
        lazy_ ? blockRanks_[blockRanks_.size() - 1]
              : uncommonBefore(this->rowCount_),
        otherValues_->rowCount());
  }

  /// Whether the view opened from stored uncommon counts, decoding isCommon
  /// flags only for the blocks a read touches.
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
    // Whole blocks of flags, and the other values between the blocks' ranks.
    std::vector<RowRange> flagRanges;
    std::vector<RowRange> otherRanges;
    for (const auto& range : ranges) {
      if (range.numRows() == 0) {
        continue;
      }
      const uint32_t first = range.startRow / kBlockRows;
      const uint32_t last = (range.endRow - 1) / kBlockRows;
      detail::appendMerged(
          flagRanges,
          first * kBlockRows,
          std::min(this->rowCount_, (last + 1) * kBlockRows));
      detail::appendMerged(
          otherRanges, blockRanks_[first], blockRanks_[last + 1]);
    }
    isCommon_->appendReadSpans(flagRanges, spans);
    otherValues_->appendReadSpans(otherRanges, spans);
  }

  ~MainlyConstantEncodingView() override {
    this->releaseVectorBuffer(blockRanks_);
    this->releaseVectorBuffer(uncommon_);
  }

  /// Passes a caller's hint down in the child's own rows: a caller about to
  /// read every row is about to read every uncommon value, and a child that
  /// decodes whole on a long read has to be told so, since each piece of the
  /// read asks it for only that piece's uncommon values.
  void willRead(uint32_t rows) const final {
    const uint64_t numOthers = otherValues_->rowCount();
    otherValues_->willRead(
        rows >= this->rowCount_
            ? static_cast<uint32_t>(numOthers)
            : static_cast<uint32_t>(numOthers * rows / this->rowCount_));
  }

 private:
  static constexpr uint32_t kWordsPerBlock = 8;
  static constexpr uint32_t kBlockRows = 64 * kWordsPerBlock;

  void buildRankDirectory(
      std::string_view isCommonStream,
      const Encoding::Options& options) {
    const uint32_t rowCount = this->rowCount_;
    const uint32_t numWords = (rowCount + 63) / 64;
    uncommon_.resize(numWords);
    std::fill(uncommon_.begin(), uncommon_.end(), 0);
    blockRanks_.resize(rowCount / kBlockRows + 1);
    if (rowCount == 0) {
      blockRanks_[0] = 0;
      return;
    }
    auto noStringBufferFactory = [](uint32_t) -> void* { return nullptr; };
    auto isCommon = EncodingFactory{options}.create(
        *this->pool_, isCommonStream, noStringBufferFactory);
    NIMBLE_CHECK_NOT_NULL(isCommon);
    NIMBLE_CHECK_EQ(isCommon->rowCount(), rowCount);
    // Decoded a block at a time, so the flags never exist whole.
    std::array<bool, kBlockRows> flags;
    uint32_t rank = 0;
    for (uint32_t start = 0; start < rowCount; start += kBlockRows) {
      blockRanks_[start / kBlockRows] = rank;
      const uint32_t count = std::min(kBlockRows, rowCount - start);
      isCommon->materialize(count, flags.data());
      for (uint32_t i = 0; i < count; ++i) {
        const uint32_t row = start + i;
        uncommon_[row / 64] |= static_cast<uint64_t>(!flags[i]) << (row % 64);
      }
      for (uint32_t w = start / 64; w < (start + count + 63) / 64; ++w) {
        rank += __builtin_popcountll(uncommon_[w]);
      }
    }
    if (rowCount % kBlockRows == 0) {
      blockRanks_[rowCount / kBlockRows] = rank;
    }
  }

  // --- Open from stored uncommon counts ---
  //
  // The counts give the rank at every block of kBlockRows rows. They are
  // decoded on open; uncommon_ is sized for every row but left unwritten,
  // and a read fills the words of the blocks it touches from the isCommon
  // view the first time each is touched.

  static constexpr uint32_t kFillStripes = 16;
  static_assert(kBlockRows == mainlyconstant::kCountBlockRows);

  void openFromUncommonCounts(
      const mainlyconstant::Payload& payload,
      const Encoding::Options& options) {
    const uint32_t rowCount = this->rowCount_;
    const uint32_t numBlocks = (rowCount + kBlockRows - 1) / kBlockRows;
    isCommon_ = detail::createTypedEncodingViewOrMaterialized<bool>(
        payload.isCommon, this->pool_, options);
    NIMBLE_CHECK_NOT_NULL(isCommon_);
    NIMBLE_CHECK_EQ(isCommon_->rowCount(), rowCount);
    auto noStringBufferFactory = [](uint32_t) -> void* { return nullptr; };
    auto counts = EncodingFactory{options}.create(
        *this->pool_, payload.uncommonCounts, noStringBufferFactory);
    NIMBLE_CHECK_NOT_NULL(counts);
    NIMBLE_CHECK_EQ(counts->rowCount(), numBlocks);
    // blockRanks_[b] is the uncommon rows before block b, with the total at
    // the end.
    blockRanks_.resize(numBlocks + 1);
    blockRanks_[0] = 0;
    counts->materialize(numBlocks, blockRanks_.data() + 1);
    for (uint32_t block = 1; block <= numBlocks; ++block) {
      blockRanks_[block] += blockRanks_[block - 1];
    }
    // One word more than the rows need, so a rank at rowCount reads a word.
    uncommon_.resize((rowCount + 63) / 64 + 1);
    filled_ = std::make_unique<std::atomic<uint8_t>[]>(numBlocks);
    for (uint32_t block = 0; block < numBlocks; ++block) {
      filled_[block].store(0, std::memory_order_relaxed);
    }
    lazy_ = true;
  }

  // Makes the flags of rows [offset, end) readable.
  void ensureRows(uint32_t offset, uint32_t end) const {
    if (!lazy_) {
      return;
    }
    const uint32_t last = (end - 1) / kBlockRows;
    for (uint32_t block = offset / kBlockRows; block <= last; ++block) {
      if (FOLLY_UNLIKELY(
              filled_[block].load(std::memory_order_acquire) == 0)) {
        fillBlock(block);
      }
    }
  }

  FOLLY_NOINLINE void fillBlock(uint32_t block) const {
    std::lock_guard<std::mutex> lock{fillMutexes_[block % kFillStripes]};
    if (filled_[block].load(std::memory_order_relaxed) != 0) {
      return;
    }
    const uint32_t start = block * kBlockRows;
    const uint32_t count = std::min(kBlockRows, this->rowCount_ - start);
    std::array<bool, kBlockRows> flags;
    isCommon_->read(start, count, flags.data());
    fillBlockFromFlags(block, flags.data());
  }

  // Writes block `block`'s words from its decoded flags and marks it filled.
  // The caller holds the block's fill mutex.
  void fillBlockFromFlags(uint32_t block, const bool* flags) const {
    const uint32_t start = block * kBlockRows;
    const uint32_t count = std::min(kBlockRows, this->rowCount_ - start);
    std::array<uint64_t, kWordsPerBlock> words{};
    // Eight flags (bytes of 0 or 1) at a time: inverted, then gathered into
    // one byte by a multiply that moves bit 8k to bit 56 + k.
    uint32_t i = 0;
    for (; i + 8 <= count; i += 8) {
      uint64_t eight;
      std::memcpy(&eight, flags + i, sizeof(eight));
      eight ^= 0x0101010101010101ULL;
      const uint64_t bits = (eight * 0x0102040810204080ULL) >> 56;
      words[i / 64] |= bits << (i % 64);
    }
    for (; i < count; ++i) {
      words[i / 64] |= static_cast<uint64_t>(!flags[i]) << (i % 64);
    }
    uint32_t uncommon = 0;
    for (const auto word : words) {
      uncommon += __builtin_popcountll(word);
    }
    NIMBLE_CHECK_EQ(uncommon, blockRanks_[block + 1] - blockRanks_[block]);
    auto* out = const_cast<uint64_t*>(uncommon_.data()) + start / 64;
    for (uint32_t w = 0; w < (count + 63) / 64; ++w) {
      out[w] = words[w];
    }
    filled_[block].store(1, std::memory_order_release);
  }

  // Decodes the flags of blocks [first, last] in one pass, skipping blocks
  // already filled.
  FOLLY_NOINLINE void bulkFill(uint32_t first, uint32_t last) const {
    constexpr uint32_t kPassBlocks = 32;
    detail::AllStripesLock<kFillStripes> lock{fillMutexes_};
    // Scratch kept per thread, so a pass does not allocate and zero it.
    thread_local std::unique_ptr<bool[]> flagScratch;
    if (flagScratch == nullptr) {
      flagScratch = std::make_unique_for_overwrite<bool[]>(
          static_cast<size_t>(kPassBlocks) * kBlockRows);
    }
    bool* const flags = flagScratch.get();
    for (uint32_t block = first; block <= last;) {
      if (filled_[block].load(std::memory_order_relaxed) != 0) {
        ++block;
        continue;
      }
      uint32_t stop = block + 1;
      while (stop <= last && stop - block < kPassBlocks &&
             filled_[stop].load(std::memory_order_relaxed) == 0) {
        ++stop;
      }
      const uint32_t start = block * kBlockRows;
      const uint32_t rows = std::min(this->rowCount_, stop * kBlockRows) - start;
      isCommon_->read(start, rows, flags);
      for (uint32_t at = block; at < stop; ++at) {
        fillBlockFromFlags(at, flags + (at - block) * kBlockRows);
      }
      block = stop;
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
    const uint32_t numBlocks = static_cast<uint32_t>(blockRanks_.size()) - 1;
    const uint32_t first = ranges.front().startRow / kBlockRows;
    const uint32_t last = (ranges.back().endRow - 1) / kBlockRows;
    if (bulkSpan_.covers(first, last) ||
        !detail::touchesGroupFraction(
            ranges.size(),
            totalRows,
            kBlockRows,
            first,
            last,
            numBlocks,
            percent,
            this->options_.viewReadWindowRows != 0)) {
      return;
    }
    const RowRange rows{
        first * kBlockRows, std::min(this->rowCount_, (last + 1) * kBlockRows)};
    isCommon_->willReadRanges({&rows, 1}, rows.numRows());
    const RowRange others{blockRanks_[first], blockRanks_[last + 1]};
    if (!others.empty()) {
      otherValues_->willReadRanges({&others, 1}, others.numRows());
    }
    bulkFill(first, last);
  }

  bool isUncommon(uint32_t row) const {
    return (uncommon_[row / 64] >> (row % 64)) & 1;
  }

  // Count of uncommon rows in [0, row): the block's count plus a popcount
  // over at most 8 words.
  uint32_t uncommonBefore(uint32_t row) const {
    const uint32_t block = row / kBlockRows;
    const uint32_t word = row / 64;
    uint32_t rank = blockRanks_[block];
    for (uint32_t w = block * kWordsPerBlock; w < word; ++w) {
      rank += __builtin_popcountll(uncommon_[w]);
    }
    if (const uint32_t bit = row % 64; bit != 0) {
      rank += __builtin_popcountll(
          uncommon_[word] & ((uint64_t{1} << bit) - 1));
    }
    return rank;
  }

  T readTypedAt(uint32_t index) const final {
    NIMBLE_CHECK_LT(index, this->rowCount_);
    ensureRows(index, index + 1);
    if (!isUncommon(index)) {
      return detail::castFromPhysicalType<T>(commonValue_);
    }
    return otherValues_->readAt(uncommonBefore(index));
  }

  void readPhysical(uint32_t offset, uint32_t length, physicalType* output)
      const final {
    this->checkReadRange(offset, length);
    if (length == 0) {
      return;
    }
    ensureRows(offset, offset + length);
    uint32_t rank = uncommonBefore(offset);
    // A long read takes its uncommon values in one read of the child and
    // places them a word of flags at a time, visiting only the set bits, so
    // the cost follows the uncommon rows and no branch depends on a row.
    if (length > kBlockRows) {
      const uint32_t numOthers = uncommonBefore(offset + length) - rank;
      std::fill(output, output + length, commonValue_);
      if (numOthers == 0) {
        return;
      }
      const auto allOthers = std::make_unique<physicalType[]>(numOthers);
      otherValues_->read(rank, numOthers, allOthers.get());
      const uint32_t end = offset + length;
      uint32_t next = 0;
      for (uint32_t word = offset / 64; word <= (end - 1) / 64; ++word) {
        uint64_t bits = uncommon_[word];
        const uint32_t wordStart = word * 64;
        if (wordStart < offset) {
          bits &= ~uint64_t{0} << (offset - wordStart);
        }
        if (end - wordStart < 64) {
          bits &= (uint64_t{1} << (end - wordStart)) - 1;
        }
        while (bits != 0) {
          const uint32_t row =
              wordStart + static_cast<uint32_t>(__builtin_ctzll(bits));
          output[row - offset] = allOthers[next++];
          bits &= bits - 1;
        }
      }
      return;
    }
    // A block of rows at a time: the uncommon values are read in bulk and
    // the common value filled around them.
    std::array<physicalType, kBlockRows> others;
    for (uint32_t done = 0; done < length;) {
      const uint32_t start = offset + done;
      const uint32_t count = std::min(kBlockRows, length - done);
      const uint32_t endRank = uncommonBefore(start + count);
      const uint32_t numOthers = endRank - rank;
      physicalType* const out = output + done;
      if (numOthers == 0) {
        std::fill(out, out + count, commonValue_);
      } else if (numOthers == count) {
        otherValues_->read(rank, count, out);
      } else {
        otherValues_->read(rank, numOthers, others.data());
        uint32_t next = 0;
        for (uint32_t i = 0; i < count; ++i) {
          out[i] = isUncommon(start + i) ? others[next++] : commonValue_;
        }
      }
      rank = endRank;
      done += count;
    }
  }

  // Bit set for each row that is not the common value.
  Vector<uint64_t> uncommon_;
  // [b] = uncommon rows in [0, b * kBlockRows).
  Vector<uint32_t> blockRanks_;
  // Set when opened from stored uncommon counts.
  bool lazy_{false};
  std::unique_ptr<TypedEncodingView<bool>> isCommon_;
  std::unique_ptr<std::atomic<uint8_t>[]> filled_;
  mutable std::array<std::mutex, kFillStripes> fillMutexes_;
  mutable detail::BulkSpan bulkSpan_;
  std::unique_ptr<TypedEncodingView<T>> otherValues_;
  physicalType commonValue_;
};

} // namespace facebook::nimble
