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
#include <bit>
#include <cstring>
#include <limits>
#include <type_traits>

#include "velox/common/base/BitUtil.h"
#include "velox/dwio/nimble/common/Varint.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"
#include "velox/dwio/nimble/encodings/views/MaterializedEncodingView.h"

namespace facebook::nimble {

template <typename T>
class FOREncodingView final : public TypedEncodingView<T> {
 public:
  using physicalType = typename TypedEncodingView<T>::physicalType;

  FOREncodingView(const FOREncodingView&) = delete;
  FOREncodingView& operator=(const FOREncodingView&) = delete;
  FOREncodingView(FOREncodingView&&) = delete;
  FOREncodingView& operator=(FOREncodingView&&) = delete;

  FOREncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : TypedEncodingView<T>{data, pool, options},
        bitWidths_{this->template getVectorBuffer<uint8_t>()},
        references_{this->template getVectorBuffer<physicalType>()},
        bitOffsets_{this->template getVectorBuffer<uint64_t>()} {
    static_assert(
        std::is_integral_v<physicalType>,
        "FOREncodingView only supports integral types");

    NIMBLE_CHECK_EQ(this->encodingType_, EncodingType::FOR);
    const char* pos = data.data() + this->dataOffset_;
    const auto compressionType =
        static_cast<CompressionType>(encoding::readChar(pos));
    frameSize_ = varint::readVarint32(&pos);
    numFrames_ = varint::readVarint32(&pos);
    firstFrameRows_ = varint::readVarint32(&pos);
    NIMBLE_CHECK_GT(frameSize_, 0);
    NIMBLE_CHECK_GT(firstFrameRows_, 0);
    NIMBLE_CHECK_LE(firstFrameRows_, frameSize_);
    NIMBLE_CHECK_EQ(
        numFrames_,
        this->rowCount_ <= firstFrameRows_ ? 1
                                           : 1 +
                velox::bits::divRoundUp(this->rowCount_ - firstFrameRows_,
                                        frameSize_));
    lastFrameRows_ = this->rowCount_ - frameRowOffset(numFrames_ - 1);
    if (std::has_single_bit(frameSize_)) {
      frameShift_ = std::countr_zero(frameSize_);
    }

    // The per-frame streams are read whole, in one pass each: a nested
    // stream may be costly to position in (Huffman decodes from a checkpoint),
    // which a read per frame would pay once per frame.
    const auto bitWidthsSize = varint::readVarint32(&pos);
    auto bitWidths = detail::createTypedEncodingViewOrMaterialized<uint8_t>(
        {pos, bitWidthsSize}, pool, options);
    NIMBLE_CHECK_NOT_NULL(bitWidths);
    NIMBLE_CHECK_EQ(bitWidths->rowCount(), numFrames_);
    bitWidths_.resize(numFrames_);
    bitWidths->read(0, numFrames_, bitWidths_.data());
    pos += bitWidthsSize;

    const auto referencesSize = varint::readVarint32(&pos);
    auto references =
        detail::createTypedEncodingViewOrMaterialized<physicalType>(
            {pos, referencesSize}, pool, options);
    NIMBLE_CHECK_NOT_NULL(references);
    NIMBLE_CHECK_EQ(references->rowCount(), numFrames_);
    references_.resize(numFrames_);
    references->read(0, numFrames_, references_.data());
    pos += referencesSize;

    bitOffsets_.resize(numFrames_);
    const auto bitOffsetsSize = varint::readVarint32(&pos);
    auto bitOffsets = detail::createTypedEncodingViewOrMaterialized<uint64_t>(
        {pos, bitOffsetsSize}, pool, options);
    NIMBLE_CHECK_NOT_NULL(bitOffsets);
    NIMBLE_CHECK_EQ(bitOffsets->rowCount(), numFrames_);
    bitOffsets->read(0, numFrames_, bitOffsets_.data());
    pos += bitOffsetsSize;

    const auto packedDataSize = varint::readVarint32(&pos);
    const auto payload = this->decompressPayload(
        compressionType, DataType::Undefined, {pos, packedDataSize});
#ifndef NDEBUG
    // Validate every frame's bit range and compute the minimum payload size.
    uint64_t requiredBits{0};
    for (uint32_t frame{0}; frame < numFrames_; ++frame) {
      const auto bitWidth = bitWidths_[frame];
      NIMBLE_CHECK_LE(bitWidth, sizeof(physicalType) * 8);
      const auto frameBits =
          static_cast<uint64_t>(frameRowCount(frame)) * bitWidth;
      NIMBLE_CHECK_LE(
          bitOffsets_[frame],
          std::numeric_limits<uint64_t>::max() - frameBits,
          "FOR packed payload bit range overflows");
      requiredBits = std::max(requiredBits, bitOffsets_[frame] + frameBits);
    }
    const auto requiredBytes =
        requiredBits / 8 + static_cast<uint64_t>(requiredBits % 8 != 0);
    NIMBLE_CHECK_GE(
        payload.size(),
        requiredBytes,
        "FOR packed payload is shorter than required");
#endif
    packedData_ = payload.data();
    packedDataBytes_ = payload.size();
  }

  void appendReadSpans(
      std::span<const RowRange> ranges,
      std::vector<EncodingView::ByteSpan>& spans) const final {
    // Each frame's bit offset and width are in memory, so a row maps to a
    // bit of the packed data.
    const std::string_view packed{
        reinterpret_cast<const char*>(packedData_), packedDataBytes_};
    const auto bitOf = [this](uint32_t row) -> uint64_t {
      const auto frame = frameIndex(row);
      return bitOffset(frame) +
          static_cast<uint64_t>(row - frameRowOffset(frame)) *
          bitWidths_[frame];
    };
    for (const auto& range : ranges) {
      if (range.numRows() == 0) {
        continue;
      }
      if (!this->appendPayloadSpan(
              packed,
              bitOf(range.startRow) / 8,
              bitOf(range.endRow - 1) / 8 + 2 * sizeof(uint64_t) + 1,
              spans)) {
        TypedEncodingView<T>::appendReadSpans(ranges, spans);
        return;
      }
    }
  }

  ~FOREncodingView() override {
    this->releaseVectorBuffer(bitOffsets_);
    this->releaseVectorBuffer(references_);
    this->releaseVectorBuffer(bitWidths_);
  }

 private:
  uint32_t frameRowCount(uint32_t frame) const {
    if (frame == numFrames_ - 1) {
      return lastFrameRows_;
    }
    if (frame == 0) {
      return firstFrameRows_;
    }
    return frameSize_;
  }

  uint32_t frameRowOffset(uint32_t frame) const {
    if (frame == 0) {
      return 0;
    }
    return firstFrameRows_ + (frame - 1) * frameSize_;
  }

  uint32_t frameIndex(uint32_t row) const {
    if (row < firstFrameRows_) {
      return 0;
    }
    // Encoders write 128-row frames; a shift avoids a division per read.
    const auto frame = 1 +
        (frameShift_ >= 0 ? (row - firstFrameRows_) >> frameShift_
                          : (row - firstFrameRows_) / frameSize_);
    NIMBLE_CHECK_LT(frame, numFrames_);
    return frame;
  }

  uint64_t bitOffset(uint32_t frame) const {
    return bitOffsets_[frame];
  }

  uint64_t byteAlignedResidualAt(uint64_t byteOffset, uint8_t bitWidth) const {
    switch (bitWidth) {
      case 8:
        return static_cast<uint8_t>(packedData_[byteOffset]);
      case 16: {
        uint16_t value;
        std::memcpy(&value, packedData_ + byteOffset, sizeof(value));
        return value;
      }
      case 32: {
        uint32_t value;
        std::memcpy(&value, packedData_ + byteOffset, sizeof(value));
        return value;
      }
      case 64: {
        uint64_t value;
        std::memcpy(&value, packedData_ + byteOffset, sizeof(value));
        return value;
      }
      default:
        return 0;
    }
  }

  uint64_t residualAt(uint64_t rowBitOffset, uint8_t bitWidth) const {
    if (bitWidth == 0) {
      return 0;
    }

    const auto byteOffset = rowBitOffset / 8;
    const auto bitOffsetInByte = rowBitOffset & 7;
    if (bitOffsetInByte == 0 &&
        (bitWidth == 8 || bitWidth == 16 || bitWidth == 32 || bitWidth == 64)) {
      return byteAlignedResidualAt(byteOffset, bitWidth);
    }

    // A fixed 8-byte load compiles to one move; only the payload's last bytes
    // need the exact-size load below.
    if (bitOffsetInByte + bitWidth <= 64 &&
        byteOffset + sizeof(uint64_t) <= packedDataBytes_) {
      uint64_t word;
      std::memcpy(&word, packedData_ + byteOffset, sizeof(word));
      word >>= bitOffsetInByte;
      return bitWidth == 64 ? word : word & ((uint64_t{1} << bitWidth) - 1);
    }

    // Velox's loadBits may overread the exact-size serialized payload. Load
    // only the bytes owned by this view, including the optional ninth byte.
    const auto bytesToRead = velox::bits::nbytes(bitOffsetInByte + bitWidth);
    uint64_t word{0};
    std::memcpy(
        &word, packedData_ + byteOffset, std::min<uint64_t>(8, bytesToRead));
    if (bytesToRead > 8) {
      word = (word >> bitOffsetInByte) |
          (static_cast<uint64_t>(
               static_cast<uint8_t>(packedData_[byteOffset + 8]))
           << (64 - bitOffsetInByte));
      return word;
    }
    word >>= bitOffsetInByte;
    const auto mask = bitWidth == 64 ? ~0ULL : ((uint64_t{1} << bitWidth) - 1);
    return word & mask;
  }

  physicalType addResidual(physicalType reference, uint64_t residual) const {
    if constexpr (std::is_signed_v<physicalType>) {
      return static_cast<physicalType>(
          static_cast<int64_t>(reference) + static_cast<int64_t>(residual));
    } else {
      return static_cast<physicalType>(reference + residual);
    }
  }

  T readTypedAt(uint32_t index) const final {
    NIMBLE_CHECK_LT(index, this->rowCount_);
    const auto frame = frameIndex(index);
    const auto positionInFrame = index - frameRowOffset(frame);
    const auto bitWidth = bitWidths_[frame];
    NIMBLE_CHECK_LE(bitWidth, sizeof(physicalType) * 8);
    const auto residual =
        residualAt(bitOffset(frame) + positionInFrame * bitWidth, bitWidth);
    const auto reference = references_[frame];
    return detail::castFromPhysicalType<T>(addResidual(reference, residual));
  }

  void readPhysical(uint32_t offset, uint32_t length, physicalType* output)
      const final {
    this->checkReadRange(offset, length);
    uint32_t outputOffset{0};
    while (outputOffset < length) {
      const auto frame = frameIndex(offset);
      const auto positionInFrame = offset - frameRowOffset(frame);
      const auto count = std::min<uint32_t>(
          length - outputOffset, frameRowCount(frame) - positionInFrame);
      readFrameRange(frame, positionInFrame, count, output + outputOffset);
      outputOffset += count;
      offset += count;
    }
  }

  void readFrameRange(
      uint32_t frame,
      uint32_t positionInFrame,
      uint32_t length,
      physicalType* output) const {
    const auto bitWidth = bitWidths_[frame];
    NIMBLE_CHECK_LE(bitWidth, sizeof(physicalType) * 8);
    const auto reference = references_[frame];
    auto rowBitOffset = bitOffset(frame) + positionInFrame * bitWidth;
    uint32_t i = 0;
    if (bitWidth == 0) {
      const auto value = addResidual(reference, 0);
      std::fill(output, output + length, value);
      return;
    }
    if (bitWidth <= 56) {
      // Every residual lies in the 64 bits loaded at its byte, so the loop
      // has no branch on the width and no dependence between rows. It stops
      // where that load would pass the payload's end.
      const uint64_t mask = (uint64_t{1} << bitWidth) - 1;
      const auto* const packed = reinterpret_cast<const uint8_t*>(packedData_);
      uint32_t fast = 0;
      if (packedDataBytes_ >= sizeof(uint64_t)) {
        const uint64_t lastBit =
            (static_cast<uint64_t>(packedDataBytes_) - sizeof(uint64_t)) * 8 + 7;
        if (rowBitOffset <= lastBit) {
          fast = static_cast<uint32_t>(std::min<uint64_t>(
              length, (lastBit - rowBitOffset) / bitWidth + 1));
        }
      }
      for (; i < fast; ++i) {
        const uint64_t bit = rowBitOffset + static_cast<uint64_t>(i) * bitWidth;
        uint64_t window;
        std::memcpy(&window, packed + (bit >> 3), sizeof(window));
        output[i] = addResidual(reference, (window >> (bit & 7)) & mask);
      }
      rowBitOffset += static_cast<uint64_t>(fast) * bitWidth;
    }
    for (; i < length; ++i) {
      output[i] = addResidual(reference, residualAt(rowBitOffset, bitWidth));
      rowBitOffset += bitWidth;
    }
  }

  uint32_t frameSize_{0};
  // log2(frameSize_) when it is a power of two, otherwise -1.
  int32_t frameShift_{-1};
  uint32_t numFrames_{0};
  uint32_t firstFrameRows_{0};
  uint32_t lastFrameRows_{0};
  Vector<uint8_t> bitWidths_;
  Vector<physicalType> references_;
  Vector<uint64_t> bitOffsets_;
  const char* packedData_{nullptr};
  uint64_t packedDataBytes_{0};
};

} // namespace facebook::nimble
