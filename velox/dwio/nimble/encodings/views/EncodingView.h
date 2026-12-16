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
#include <cmath>
#include <mutex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <sys/mman.h>

#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/compression/Compression.h"
#include "velox/dwio/nimble/encodings/common/Encoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingType.h"
#include "velox/dwio/nimble/velox/RowRange.h"

namespace facebook::nimble {

namespace detail {

/// Appends rows [begin, end) to an ascending range list, extending the last
/// range when the new one touches or overlaps it.
inline void
appendMerged(std::vector<RowRange>& ranges, uint32_t begin, uint32_t end) {
  if (begin >= end) {
    return;
  }
  if (!ranges.empty() && begin <= ranges.back().endRow) {
    ranges.back().endRow = std::max(ranges.back().endRow, end);
    return;
  }
  ranges.emplace_back(begin, end);
}

/// Whether a read of `numRanges` ranges holding `totalRows` rows, lying in
/// index groups [firstGroup, lastGroup] of a stream with `numGroups` groups of
/// `rowsPerGroup` rows on average, is expected to touch at least `percent` of
/// the stream's groups. Estimated from the counts alone, as if the ranges
/// were spread evenly over the span, so it costs nothing per range.
inline bool touchesGroupFraction(
    uint64_t numRanges,
    uint64_t totalRows,
    double rowsPerGroup,
    uint32_t firstGroup,
    uint32_t lastGroup,
    uint32_t numGroups,
    uint32_t percent,
    bool relativeToSpan = false) {
  if (percent == 0 || numGroups == 0 || lastGroup < firstGroup) {
    return false;
  }
  const double span = static_cast<double>(lastGroup - firstGroup) + 1.0;
  const double draws = static_cast<double>(numRanges) +
      static_cast<double>(totalRows) / rowsPerGroup;
  const double touched = span * (1.0 - std::exp(-draws / span));
  // A windowed reader (Encoding::Options::viewReadWindowRows) hints one
  // window at a time, so the share is of the groups the window spans.
  return touched * 100.0 >= static_cast<double>(percent) *
      (relativeToSpan ? span : static_cast<double>(numGroups));
}

/// The span of index groups a view has decoded in one pass, so a repeated
/// hint for rows inside it returns at once.
class BulkSpan {
 public:
  bool covers(uint32_t first, uint32_t last) const {
    const uint64_t span = span_.load(std::memory_order_acquire);
    return static_cast<uint32_t>(span >> 32) <= first &&
        last < static_cast<uint32_t>(span);
  }

  // Records [first, last], merged with the recorded span when they touch.
  void add(uint32_t first, uint32_t last) {
    const uint64_t span = span_.load(std::memory_order_relaxed);
    uint32_t low = static_cast<uint32_t>(span >> 32);
    uint32_t high = static_cast<uint32_t>(span);
    if (low < high && first <= high && low <= last + 1) {
      low = std::min(low, first);
      high = std::max(high, last + 1);
    } else {
      low = first;
      high = last + 1;
    }
    span_.store(
        (static_cast<uint64_t>(low) << 32) | high, std::memory_order_release);
  }

 private:
  // Low group in the high half, one past the high group in the low half.
  std::atomic<uint64_t> span_{0};
};

/// Holds every stripe of a view's fill mutexes, for a pass over many groups.
template <size_t N>
class AllStripesLock {
 public:
  explicit AllStripesLock(std::array<std::mutex, N>& mutexes)
      : mutexes_{mutexes} {
    for (auto& mutex : mutexes_) {
      mutex.lock();
    }
  }
  ~AllStripesLock() {
    for (auto& mutex : mutexes_) {
      mutex.unlock();
    }
  }
  AllStripesLock(const AllStripesLock&) = delete;
  AllStripesLock& operator=(const AllStripesLock&) = delete;

 private:
  std::array<std::mutex, N>& mutexes_;
};

} // namespace detail

class EncodingView {
 public:
  /// A byte range of an encoded stream.
  struct ByteSpan {
    const char* data;
    size_t size;
  };

  /// Appends the byte ranges of the encoded stream that a read of `ranges`
  /// (ascending and disjoint) loads, computed from the view's open state
  /// without decoding, so a reader on storage can request them before the
  /// read. May overestimate; a view that cannot tell names its whole stream,
  /// which is the default.
  virtual void appendReadSpans(
      std::span<const RowRange> ranges,
      std::vector<ByteSpan>& spans) const {
    if (!ranges.empty()) {
      spans.push_back({data_.data(), data_.size()});
    }
  }
  EncodingView(const EncodingView&) = delete;
  EncodingView& operator=(const EncodingView&) = delete;
  EncodingView(EncodingView&&) = delete;
  EncodingView& operator=(EncodingView&&) = delete;

  virtual ~EncodingView();

  /// Reads the physical value at the given row index into a typed output
  /// buffer.
  virtual void readAt(uint32_t index, void* output) const = 0;

  /// Reads physical values at the given row indices into a typed output buffer.
  virtual void readAt(std::span<const uint32_t> indices, void* output)
      const = 0;

  /// Reads physical values in the given row range into a typed output buffer.
  virtual void read(uint32_t offset, uint32_t length, void* output) const = 0;

  /// Reads selected physical values densely and reports null output positions.
  /// Non-nullable views ignore `setNull` and return `indices.size()`.
  virtual uint32_t read(
      std::span<const uint32_t> indices,
      const std::function<void(uint32_t)>& setNull,
      void* output) const;

  /// Reads ordered, disjoint source ranges densely and reports null output
  /// positions. Non-nullable views ignore `setNull`.
  virtual uint32_t read(
      std::span<const RowRange> ranges,
      const std::function<void(uint32_t)>& setNull,
      void* output) const = 0;

  /// Tells the view that the caller is about to read `rows` of its rows in
  /// several smaller reads, as a parent that decodes in fixed-size chunks
  /// does. A view whose one-pass decode beats its per-row path on a read
  /// that long may decode once here; reads are correct without the hint.
  virtual void willRead(uint32_t /*rows*/) const {}

  /// A caller about to read `ranges` (ascending and disjoint, `totalRows`
  /// rows in all) in pieces says so here. A view opened from a stored open
  /// index may decode the groups the list covers in one pass
  /// (Encoding::Options::storedOpenIndexBulkPercent); reads are correct
  /// without the hint.
  virtual void willReadRanges(
      std::span<const RowRange> /*ranges*/,
      uint64_t /*totalRows*/) const {}

 protected:
  // Asks for huge pages behind a large array that is about to be written
  // for the first time (an open state filled as reads arrive), so filling
  // it takes a page fault per 2 MiB rather than per 4 KiB. A hint: ignored
  // where transparent huge pages are off.
  static constexpr bool kAdviseHugePages = true;
  static void adviseHugePages(const void* data, size_t bytes) {
    constexpr uintptr_t kHugePage = uintptr_t{2} << 20;
    if (!kAdviseHugePages || bytes < 2 * kHugePage) {
      return;
    }
    const auto address = reinterpret_cast<uintptr_t>(data);
    const uintptr_t begin = (address + kHugePage - 1) & ~(kHugePage - 1);
    const uintptr_t end = (address + bytes) & ~(kHugePage - 1);
    if (begin < end) {
      ::madvise(reinterpret_cast<void*>(begin), end - begin, MADV_HUGEPAGE);
    }
  }

  // Asks the OS to read the pages behind `spans` ahead (MADV_WILLNEED) and
  // returns at once: spans are sorted, those closer than kReadAheadGapBytes
  // merged, and each request is at most `requestBytes`. On memory that no file backs, or that is
  // resident, it costs only the calls. `spans` is consumed.
  static constexpr size_t kReadAheadGapBytes = 64 * 1024;
  static void adviseWillNeed(
      std::vector<ByteSpan>& spans,
      size_t requestBytes = 128 * 1024) {
    if (spans.empty()) {
      return;
    }
    std::sort(spans.begin(), spans.end(), [](const auto& a, const auto& b) {
      return a.data < b.data;
    });
    static const uintptr_t kPage = static_cast<uintptr_t>(::getpagesize());
    const auto issue = [requestBytes](uintptr_t begin, uintptr_t end) {
      begin &= ~(kPage - 1);
      for (; begin < end; begin += requestBytes) {
        ::madvise(
            reinterpret_cast<void*>(begin),
            std::min<uintptr_t>(requestBytes, end - begin),
            MADV_WILLNEED);
      }
    };
    auto begin = reinterpret_cast<uintptr_t>(spans.front().data);
    auto end = begin + spans.front().size;
    for (size_t i = 1; i < spans.size(); ++i) {
      const auto at = reinterpret_cast<uintptr_t>(spans[i].data);
      if (at > end + kReadAheadGapBytes) {
        issue(begin, end);
        begin = at;
      }
      end = std::max<uintptr_t>(end, at + spans[i].size);
    }
    issue(begin, end);
    spans.clear();
  }

  // Appends bytes [begin, end) of `payload` (clamped to it) when the payload
  // lies in the encoded stream; false when it does not, as a decompressed
  // payload does not.
  bool appendPayloadSpan(
      std::string_view payload,
      uint64_t begin,
      uint64_t end,
      std::vector<ByteSpan>& spans) const {
    if (payload.data() < data_.data() ||
        payload.data() + payload.size() > data_.data() + data_.size()) {
      return false;
    }
    end = std::min<uint64_t>(end, payload.size());
    if (begin < end) {
      spans.push_back({payload.data() + begin, end - begin});
    }
    return true;
  }

 public:

  /// Returns the number of rows in the encoded stream.
  uint32_t rowCount() const {
    return rowCount_;
  }

  /// Returns the encoding type backing this view.
  EncodingType encodingType() const {
    return encodingType_;
  }

  /// Returns the logical data type stored by this view.
  DataType dataType() const {
    return dataType_;
  }

 protected:
  EncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : data_{data},
        pool_{pool},
        options_{options},
        encodingType_{EncodingPrefix::encodingType(data)},
        dataType_{EncodingPrefix::readDataType(data)},
        rowCount_{
            EncodingPrefix::readRowCount(data, options.useVarintRowCount)},
        dataOffset_{
            EncodingPrefix::prefixSize(data, options.useVarintRowCount)} {
    NIMBLE_CHECK_NOT_NULL(pool_);
  }

  template <typename V>
  Vector<V> getVectorBuffer() const {
    if (auto* bufferPool = options_.bufferPool) {
      if (auto buffer = bufferPool->get()) {
        return Vector<V>{std::move(buffer)};
      }
    }
    return Vector<V>{pool_};
  }

  void releaseVectorBuffer(auto& vector) const {
    if (auto* bufferPool = options_.bufferPool) {
      bufferPool->release(vector.releaseBuffer());
    }
  }

  void checkReadRange(uint32_t offset, uint32_t length) const {
    NIMBLE_CHECK_LE(offset, rowCount_);
    NIMBLE_CHECK_LE(length, rowCount_ - offset);
  }

  uint32_t checkReadRanges(std::span<const RowRange> ranges) const {
    uint32_t numRows{0};
    for (size_t i{0}; i < ranges.size(); ++i) {
      const auto& range = ranges[i];
      NIMBLE_CHECK(!range.empty(), "Read range must not be empty");
      checkReadRange(range.startRow, range.numRows());
      if (i > 0) {
        NIMBLE_CHECK_LE(
            ranges[i - 1].endRow,
            range.startRow,
            "Read ranges must be ordered and disjoint");
      }
      numRows += range.numRows();
    }
    return numRows;
  }

  // Returns uncompressed bytes while retaining decompressed storage for the
  // lifetime of the view. May be called at most once per view.
  std::string_view decompressPayload(
      CompressionType compressionType,
      DataType dataType,
      std::string_view payload);

  std::string_view data_;
  velox::memory::MemoryPool* pool_;
  Encoding::Options options_;
  EncodingType encodingType_;
  DataType dataType_;
  uint32_t rowCount_;
  uint32_t dataOffset_;
  // Keeps a codec-expanded payload alive for the lifetime of the view.
  velox::BufferPtr decompressedPayload_;
};

template <typename T>
class TypedEncodingView : public EncodingView {
 public:
  using physicalType = typename TypeTraits<T>::physicalType;
  using EncodingView::read;

  T readAt(uint32_t index) const {
    return readTypedAt(index);
  }

  void readAt(std::span<const uint32_t> indices, physicalType* output) const {
    readAt(indices, static_cast<void*>(output));
  }

  void read(uint32_t offset, uint32_t length, physicalType* output) const {
    read(offset, length, static_cast<void*>(output));
  }

  void readAt(uint32_t index, void* output) const final {
    *static_cast<physicalType*>(output) = readPhysicalAt(index);
  }

  void readAt(std::span<const uint32_t> indices, void* output) const final {
    readPhysicalAt(indices, static_cast<physicalType*>(output));
  }

  void read(uint32_t offset, uint32_t length, void* output) const final {
    readPhysical(offset, length, static_cast<physicalType*>(output));
  }

  // Delegates to readPhysicalRanges so a view can decode across ranges in one
  // pass instead of probing each row individually.
  uint32_t read(
      std::span<const RowRange> ranges,
      const std::function<void(uint32_t)>& /*setNull*/,
      void* output) const override {
    const auto numRows = this->checkReadRanges(ranges);
    readPhysicalRanges(ranges, static_cast<physicalType*>(output));
    return numRows;
  }

 protected:
  TypedEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : EncodingView{data, pool, options} {}

  virtual void readPhysical(
      uint32_t offset,
      uint32_t length,
      physicalType* output) const = 0;

  virtual physicalType readPhysicalAt(uint32_t index) const {
    return castToPhysicalType(readTypedAt(index));
  }

  // Reads arbitrary row indices. Repeated and contiguous runs reuse cheaper
  // scalar-fill and range reads before falling back to per-index reads.
  virtual void readPhysicalAt(
      std::span<const uint32_t> indices,
      physicalType* output) const {
    size_t outputOffset{0};
    while (outputOffset < indices.size()) {
      const auto firstIndex = indices[outputOffset];
      if (outputOffset + 1 == indices.size()) {
        output[outputOffset] = readPhysicalAt(firstIndex);
        return;
      }

      const auto secondIndex = indices[outputOffset + 1];
      if (secondIndex == firstIndex) {
        size_t repeatedLength{2};
        while (outputOffset + repeatedLength < indices.size() &&
               indices[outputOffset + repeatedLength] == firstIndex) {
          ++repeatedLength;
        }
        const auto value = readPhysicalAt(firstIndex);
        std::fill(
            output + outputOffset,
            output + outputOffset + repeatedLength,
            value);
        outputOffset += repeatedLength;
        continue;
      }

      if (secondIndex == static_cast<uint64_t>(firstIndex) + 1) {
        size_t rangeLength{2};
        while (outputOffset + rangeLength < indices.size() &&
               indices[outputOffset + rangeLength] ==
                   static_cast<uint64_t>(firstIndex) + rangeLength) {
          ++rangeLength;
        }
        readPhysical(
            firstIndex,
            static_cast<uint32_t>(rangeLength),
            output + outputOffset);
        outputOffset += rangeLength;
        continue;
      }

      output[outputOffset++] = readPhysicalAt(firstIndex);
    }
  }

  // Default per-range read; an encoding whose point read is not cheap
  // relative to its bulk decode should override this to plan across ranges.
  virtual void readPhysicalRanges(
      std::span<const RowRange> ranges,
      physicalType* output) const {
    for (const auto& range : ranges) {
      const uint32_t length = range.numRows();
      if (length == 1) {
        *output = readPhysicalAt(range.startRow);
      } else {
        readPhysical(range.startRow, length, output);
      }
      output += length;
    }
  }

  virtual T readTypedAt(uint32_t index) const = 0;

  static physicalType castToPhysicalType(T value) {
    if constexpr (isFloatingPointType<T>()) {
      static_assert(sizeof(T) == sizeof(physicalType));
      return reinterpret_cast<const physicalType&>(value);
    } else {
      return value;
    }
  }
};

} // namespace facebook::nimble
