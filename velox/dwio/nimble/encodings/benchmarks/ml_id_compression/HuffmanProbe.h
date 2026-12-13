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
#include <chrono>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Varint.h"
#include "velox/dwio/nimble/encodings/HuffmanEncoding.h"
#include "velox/dwio/nimble/encodings/views/HuffmanEncodingView.h"

// --mlidc_huffman_probe: decode speed of the Huffman streams nested in a
// column, with the reference decoder and with huffman::Decoder.

namespace facebook::nimble::mlidc {

namespace huffman_probe {

// Fastest of `repeats` runs, in nanoseconds.
template <typename F>
double bestNanos(int repeats, F&& run) {
  double best = 1e300;
  for (int i = 0; i < repeats; ++i) {
    const auto start = std::chrono::steady_clock::now();
    run();
    const auto stop = std::chrono::steady_clock::now();
    best = std::min(
        best,
        static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start)
                .count()));
  }
  return best;
}

template <typename T>
void probeTyped(
    const std::string& label,
    std::string_view stream,
    velox::memory::MemoryPool& pool) {
  const uint32_t rows = EncodingPrefix::readRowCount(stream, false);
  const char* pos = stream.data() + EncodingPrefix::prefixSize(stream, false);
  const uint32_t symbols = varint::readVarint32(&pos);
  const auto tableLog = static_cast<uint32_t>(static_cast<uint8_t>(*pos));
  std::vector<T> out(rows);
  std::vector<T> expected(rows);
  std::mt19937 rng{7};
  std::vector<uint32_t> points(std::min<uint32_t>(rows, 200'000));
  for (auto& point : points) {
    point = rng() % rows;
  }
  std::cout << "  [huffman] " << label << " type=" << sizeof(T) * 8
            << " symbols=" << rows << " alphabet=" << symbols
            << " max_code_bits=" << tableLog << " bytes=" << stream.size()
            << " bits_per_symbol=" << 8.0 * stream.size() / rows;
  for (const bool reference : {true, false}) {
    Encoding::Options options;
    options.huffmanReferenceDecoder = reference;
    const char* name = reference ? "ref" : "new";
    const double bulk = bestNanos(5, [&] {
      HuffmanEncoding<T> encoding{pool, stream, nullptr, options};
      encoding.materialize(rows, out.data());
    });
    if (reference) {
      expected = out;
    } else {
      NIMBLE_CHECK(out == expected, "Huffman decoders disagree (bulk).");
    }
    std::cout << " " << name << "_bulk_ns=" << bulk / rows;
    HuffmanEncodingView<T> view{stream, &pool, options};
    const EncodingView& reader = view;
    for (const uint32_t piece : {64u, 1'024u, 16'384u}) {
      const double ranged = bestNanos(3, [&] {
        for (uint32_t offset = 0; offset < rows; offset += piece) {
          reader.read(offset, std::min(piece, rows - offset), out.data() + offset);
        }
      });
      NIMBLE_CHECK(out == expected, "Huffman decoders disagree (range).");
      std::cout << " " << name << "_range" << piece << "_ns=" << ranged / rows;
    }
    T sum{};
    const double point = bestNanos(3, [&] {
      for (const auto index : points) {
        T value;
        reader.readAt(index, &value);
        sum = static_cast<T>(sum + value);
      }
    });
    T expectedSum{};
    for (const auto index : points) {
      expectedSum = static_cast<T>(expectedSum + expected[index]);
    }
    NIMBLE_CHECK(
        sum == static_cast<T>(3 * expectedSum),
        "Huffman decoders disagree (point).");
    std::cout << " " << name << "_point_ns=" << point / points.size();
  }
  std::cout << "\n";
}

inline void probe(
    const std::string& label,
    std::string_view stream,
    velox::memory::MemoryPool& pool) {
  switch (EncodingPrefix::readDataType(stream)) {
    case DataType::Uint8:
      return probeTyped<uint8_t>(label, stream, pool);
    case DataType::Uint16:
      return probeTyped<uint16_t>(label, stream, pool);
    case DataType::Uint32:
      return probeTyped<uint32_t>(label, stream, pool);
    case DataType::Uint64:
      return probeTyped<uint64_t>(label, stream, pool);
    default:
      std::cout << "  [huffman] " << label << " skipped (data type)\n";
  }
}

} // namespace huffman_probe

/// Opens `target`'s view with an observer installed and probes every Huffman
/// stream of at least `minSymbols` symbols it opens.
template <typename Target>
void probeHuffmanStreams(
    Target& target,
    const std::string& label,
    uint32_t minSymbols = 10'000) {
  std::vector<std::string_view> streams;
  huffman::streamObserver() = [&](std::string_view stream) {
    streams.push_back(stream);
  };
  target.discardAccessStructure();
  target.buildAccessStructure();
  huffman::streamObserver() = nullptr;
  auto pool = velox::memory::memoryManager()->addLeafPool("huffman_probe");
  std::cout << "  [huffman] " << label << " streams=" << streams.size() << "\n";
  for (const auto stream : streams) {
    if (EncodingPrefix::readRowCount(stream, false) >= minSymbols) {
      huffman_probe::probe(label, stream, *pool);
    }
  }
}

} // namespace facebook::nimble::mlidc
