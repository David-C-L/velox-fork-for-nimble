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
#include <cstdint>
#include <cstring>
#include <functional>
#include <string_view>
#include <vector>

#include <folly/CPortability.h>
#include <folly/Likely.h>

#include "velox/dwio/nimble/common/Exceptions.h"

namespace facebook::nimble::huffman {

/// Called with every Huffman stream a decoder or view opens, when set.
/// Measurement only: lets a driver collect the Huffman streams nested in a
/// column. Not thread safe to set while streams are being opened.
inline std::function<void(std::string_view)>& streamObserver() {
  static std::function<void(std::string_view)> observer;
  return observer;
}

/// Decodes HuffmanEncoding's bitstream (LSB-first codes, a bit offset every
/// `kStride` rows, four zero bytes after the last code). Same output as
/// decoding one code at a time from the nearest checkpoint, by three means:
///
///  - Long reads decode kLanes checkpoint blocks in lockstep. Each block
///    starts at a stored bit offset, so the blocks are independent and their
///    table lookups overlap instead of waiting on each other.
///  - Other sequential reads take several codes from one 64-bit load.
///  - A point read skips the codes before its row several at a time, through
///    a table that maps the next kSkipLog bits to the number of whole codes
///    in them and their total length.
///
/// `Entry` is the caller's decode-table entry: `symbol` (alphabet index) and
/// `bits` (code length, zero for an unused slot), indexed by the next
/// `tableLog` bits.
template <typename Value, typename Entry>
class Decoder {
 public:
  static constexpr uint32_t kStride = 256;
  static constexpr uint32_t kLanes = 8;
  static constexpr uint32_t kHalfLanes = 4;
  static constexpr uint32_t kSkipLog = 11;
  static constexpr uint32_t kMaxCodeBits = 12;

  void init(
      const Entry* table,
      uint8_t tableLog,
      const Value* alphabet,
      const uint32_t* checkpoints,
      uint32_t numCheckpoints,
      const uint8_t* bitstream,
      uint32_t bitstreamBytes,
      uint32_t rowCount) {
    NIMBLE_CHECK_LE(tableLog, kMaxCodeBits);
    table_ = table;
    mask_ = (1u << tableLog) - 1;
    alphabet_ = alphabet;
    checkpoints_ = checkpoints;
    numCheckpoints_ = numCheckpoints;
    bitstream_ = bitstream;
    bitstreamBytes_ = bitstreamBytes;
    rowCount_ = rowCount;
    // Whole codes in each kSkipLog-bit window. A code is identified by its
    // own bits, so a lookup with the unknown high bits zero finds it exactly
    // when its length fits in the bits that are known.
    skip_.resize(size_t{1} << kSkipLog);
    for (uint32_t window = 0; window < skip_.size(); ++window) {
      uint32_t used = 0;
      uint32_t count = 0;
      while (used < kSkipLog) {
        const auto entry = table_[(window >> used) & mask_];
        if (entry.bits == 0 || entry.bits > kSkipLog - used) {
          break;
        }
        used += entry.bits;
        ++count;
      }
      skip_[window] = {static_cast<uint8_t>(count), static_cast<uint8_t>(used)};
    }
  }

  /// The value of row `row`.
  Value at(uint32_t row) const {
    uint64_t position = checkpoints_[row / kStride];
    uint32_t pending = row % kStride;
    while (pending > 0) {
      const uint32_t window = load32(position);
      const auto skip = skip_[window & ((1u << kSkipLog) - 1)];
      if (skip.count != 0 && skip.count <= pending) {
        position += skip.bits;
        pending -= skip.count;
      } else {
        position += entryAt(window).bits;
        --pending;
      }
    }
    return alphabet_[entryAt(load32(position)).symbol];
  }

  /// Rows [offset, offset + length) into `output`.
  void range(uint32_t offset, uint32_t length, Value* output) const {
    if (length == 0) {
      return;
    }
    const uint32_t end = offset + length;
    uint32_t row = offset;
    // Up to the first checkpoint, or the whole of a short read.
    if (row % kStride != 0 || length < kStride) {
      uint64_t position = checkpoints_[row / kStride];
      skipCodes(position, row % kStride);
      const uint32_t count = std::min(end, (row / kStride + 1) * kStride) - row;
      sequential(position, count, output);
      row += count;
    }
    // Whole checkpoint blocks, kLanes at a time, then kHalfLanes.
    while (end - row >= kLanes * kStride && lanesFit(row / kStride, kLanes)) {
      lanes<kLanes>(row / kStride, output + (row - offset));
      row += kLanes * kStride;
    }
    while (end - row >= kHalfLanes * kStride &&
           lanesFit(row / kStride, kHalfLanes)) {
      lanes<kHalfLanes>(row / kStride, output + (row - offset));
      row += kHalfLanes * kStride;
    }
    // What is left, one block at a time.
    while (row < end) {
      uint64_t position = checkpoints_[row / kStride];
      const uint32_t count = std::min(end - row, kStride);
      sequential(position, count, output + (row - offset));
      row += count;
    }
  }

 private:
  struct Skip {
    uint8_t count;
    uint8_t bits;
  };

  // The 32 bits at bit `position`, of which at least 25 are from there on.
  uint32_t load32(uint64_t position) const {
    const uint64_t byte = position >> 3;
    uint32_t bits = 0;
    if (FOLLY_LIKELY(byte + sizeof(bits) <= bitstreamBytes_)) {
      std::memcpy(&bits, bitstream_ + byte, sizeof(bits));
    } else {
      NIMBLE_CHECK_LT(byte, bitstreamBytes_, "Huffman bitstream overrun.");
      std::memcpy(&bits, bitstream_ + byte, bitstreamBytes_ - byte);
    }
    return bits >> (position & 7);
  }

  Entry entryAt(uint32_t window) const {
    const auto entry = table_[window & mask_];
    NIMBLE_CHECK_GT(entry.bits, 0, "Invalid Huffman code.");
    return entry;
  }

  void skipCodes(uint64_t& position, uint32_t pending) const {
    while (pending > 0) {
      const uint32_t window = load32(position);
      const auto skip = skip_[window & ((1u << kSkipLog) - 1)];
      if (skip.count != 0 && skip.count <= pending) {
        position += skip.bits;
        pending -= skip.count;
      } else {
        position += entryAt(window).bits;
        --pending;
      }
    }
  }

  // `count` codes from `position` on, four per 64-bit load while the load
  // stays inside the stream.
  void sequential(uint64_t& position, uint32_t count, Value* output) const {
    constexpr uint32_t kPerLoad = 4;
    static_assert(kPerLoad * kMaxCodeBits + 7 <= 64);
    uint32_t done = 0;
    while (count - done >= kPerLoad &&
           (position >> 3) + sizeof(uint64_t) <= bitstreamBytes_) {
      uint64_t window;
      std::memcpy(&window, bitstream_ + (position >> 3), sizeof(window));
      window >>= position & 7;
      uint32_t used = 0;
      uint32_t valid = 1;
      for (uint32_t i = 0; i < kPerLoad; ++i) {
        const auto entry = table_[window & mask_];
        output[done + i] = alphabet_[entry.symbol];
        window >>= entry.bits;
        used += entry.bits;
        valid &= entry.bits != 0;
      }
      NIMBLE_CHECK(valid != 0, "Invalid Huffman code.");
      position += used;
      done += kPerLoad;
    }
    for (; done < count; ++done) {
      const auto entry = entryAt(load32(position));
      output[done] = alphabet_[entry.symbol];
      position += entry.bits;
    }
  }

  // Whether blocks [block, block + numLanes) can be decoded in lockstep:
  // each must be whole, and no lane may read past the stream even if its
  // codes were all of the longest length.
  bool lanesFit(uint32_t block, uint32_t numLanes) const {
    constexpr uint64_t kWorstBytes = kStride * kMaxCodeBits / 8 + sizeof(uint32_t) + 1;
    if (static_cast<uint64_t>(block + numLanes) * kStride > rowCount_) {
      return false;
    }
    for (uint32_t lane = 0; lane < numLanes; ++lane) {
      if ((checkpoints_[block + lane] >> 3) + kWorstBytes > bitstreamBytes_) {
        return false;
      }
    }
    return true;
  }

  template <uint32_t kNumLanes>
  FOLLY_ALWAYS_INLINE void lanes(uint32_t block, Value* output) const {
    std::array<uint64_t, kNumLanes> positions;
    for (uint32_t lane = 0; lane < kNumLanes; ++lane) {
      positions[lane] = checkpoints_[block + lane];
    }
    const Entry* const table = table_;
    const Value* const alphabet = alphabet_;
    const uint8_t* const bitstream = bitstream_;
    const uint32_t mask = mask_;
    uint32_t valid = 1;
    for (uint32_t i = 0; i < kStride; ++i) {
      for (uint32_t lane = 0; lane < kNumLanes; ++lane) {
        uint32_t window;
        std::memcpy(
            &window, bitstream + (positions[lane] >> 3), sizeof(window));
        window >>= positions[lane] & 7;
        const auto entry = table[window & mask];
        output[lane * kStride + i] = alphabet[entry.symbol];
        positions[lane] += entry.bits;
        valid &= entry.bits != 0;
      }
    }
    NIMBLE_CHECK(valid != 0, "Invalid Huffman code.");
  }

  const Entry* table_{nullptr};
  uint32_t mask_{0};
  const Value* alphabet_{nullptr};
  const uint32_t* checkpoints_{nullptr};
  uint32_t numCheckpoints_{0};
  const uint8_t* bitstream_{nullptr};
  uint32_t bitstreamBytes_{0};
  uint32_t rowCount_{0};
  std::vector<Skip> skip_;
};

} // namespace facebook::nimble::huffman
