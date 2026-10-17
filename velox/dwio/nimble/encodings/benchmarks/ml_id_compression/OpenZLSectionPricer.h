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

#ifdef NIMBLE_ENABLE_EXPERIMENTAL_ENCODINGS

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/compression/Compression.h"
#include "velox/dwio/nimble/encodings/benchmarks/ml_id_compression/OpenZLBenchTarget.h"
#include "velox/dwio/nimble/encodings/benchmarks/ml_id_compression/SubstreamCompression.h"
#include "velox/dwio/nimble/encodings/subintsplit/SplitSelector.h"

/// OpenZL-aware split selection (evaluation only).
///
/// Builds a SelectorConfig::sectionSizePricer that prices a candidate section
/// by the bytes OpenZL compresses its sampled values to, stored as SubIntSplit
/// stores a section: right-aligned, narrowed to the smallest of 8, 16, 32 and
/// 64 bits that holds the section. Two OpenZL setups are offered:
///
///   nimble          Nimble's OpenZLCompressor, through Compression::compress
///                   with the policy --mlidc_substream_compression=OpenZL
///                   hands every sub-stream. This is the compressor a Trivial
///                   section's stream is given at encode time, so the price
///                   and the stored bytes use the same graph.
///   select_numeric  openzlCompressNumeric (OpenZL's select_numeric graph),
///                   the graph of the openzl/auto arm.
///
/// A compressed frame carries a fixed header the sample pays once and the
/// full stream pays once too, so scaling the sample's whole frame by
/// rows/sample would charge that header thousands of times. With
/// amortiseHeader the pricer charges the sample's bytes above a one-value
/// frame's at the sample rate and the one-value frame itself once per stream.
namespace facebook::nimble::mlidc {

enum class OpenZLPricerGraph { kNimble, kSelectNumeric };

/// Calls and wall time the pricer spent, for the drivers to report.
struct SectionPricerStats {
  std::atomic<uint64_t> calls{0};
  std::atomic<uint64_t> nanos{0};

  void reset() {
    calls = 0;
    nanos = 0;
  }
};

inline SectionPricerStats& sectionPricerStats() {
  static SectionPricerStats stats;
  return stats;
}

/// Storage bytes per value SubIntSplit gives a section of `bitWidth` bits.
inline int pricerStorageBytes(int bitWidth) {
  return bitWidth <= 8 ? 1 : bitWidth <= 16 ? 2 : bitWidth <= 32 ? 4 : 8;
}

inline velox::memory::MemoryPool& pricerPool() {
  static std::shared_ptr<velox::memory::MemoryPool> root =
      velox::memory::memoryManager()->addRootPool("mlidc_openzl_pricer");
  static std::shared_ptr<velox::memory::MemoryPool> leaf =
      root->addLeafChild("mlidc_openzl_pricer");
  return *leaf;
}

/// OpenZL-compressed bytes of `count` narrowed values under `graph`.
template <typename U>
size_t openzlCompressedBytes(
    OpenZLPricerGraph graph,
    const U* data,
    size_t count) {
  if (graph == OpenZLPricerGraph::kSelectNumeric) {
    std::string out;
    return openzlCompressNumeric<U>(data, count, out);
  }
  BenchCompressPolicy policy{CompressionType::OpenZL};
  auto result = Compression::compress(
      pricerPool(),
      std::string_view(
          reinterpret_cast<const char*>(data), count * sizeof(U)),
      TypeTraits<U>::dataType,
      /*bitWidth=*/0,
      policy);
  NIMBLE_CHECK(
      result.compressionType == CompressionType::OpenZL &&
          result.buffer.has_value(),
      "OpenZL section pricer: compressor declined the section.");
  return result.buffer->size();
}

/// Narrows `values` to U and compresses them.
template <typename U>
size_t narrowedCompressedBytes(
    OpenZLPricerGraph graph,
    std::span<const uint64_t> values) {
  std::vector<U> narrowed(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    narrowed[i] = static_cast<U>(values[i]);
  }
  return openzlCompressedBytes<U>(graph, narrowed.data(), narrowed.size());
}

inline size_t sectionCompressedBytes(
    OpenZLPricerGraph graph,
    std::span<const uint64_t> values,
    int bitWidth) {
  switch (pricerStorageBytes(bitWidth)) {
    case 1:
      return narrowedCompressedBytes<uint8_t>(graph, values);
    case 2:
      return narrowedCompressedBytes<uint16_t>(graph, values);
    case 4:
      return narrowedCompressedBytes<uint32_t>(graph, values);
    default:
      return narrowedCompressedBytes<uint64_t>(graph, values);
  }
}

/// Parses --mlidc_sis_openzl_pricing. Empty or "off" disables.
inline std::optional<OpenZLPricerGraph> parseOpenZLPricerGraph(
    const std::string& name) {
  if (name.empty() || name == "off") {
    return std::nullopt;
  }
  if (name == "nimble") {
    return OpenZLPricerGraph::kNimble;
  }
  NIMBLE_CHECK(
      name == "select_numeric",
      "--mlidc_sis_openzl_pricing must be off, nimble or select_numeric: {}",
      name);
  return OpenZLPricerGraph::kSelectNumeric;
}

/// Installs the OpenZL pricer on `cfg`. See the file comment.
inline void installOpenZLSectionPricer(
    subintsplit::SelectorConfig& cfg,
    OpenZLPricerGraph graph,
    bool amortiseHeader) {
  // A one-value frame per storage width: the header part of any frame.
  std::array<double, 4> headerBytes{};
  if (amortiseHeader) {
    const std::array<uint64_t, 1> zero{0};
    const std::array<int, 4> widths{8, 16, 32, 64};
    for (size_t i = 0; i < widths.size(); ++i) {
      headerBytes[i] = static_cast<double>(
          sectionCompressedBytes(graph, zero, widths[i]));
    }
  }
  cfg.sectionSizePricer = [graph, headerBytes](
                              std::span<const uint64_t> values,
                              int bitWidth,
                              size_t fullCount) -> double {
    const auto start = std::chrono::steady_clock::now();
    const double bytes =
        static_cast<double>(sectionCompressedBytes(graph, values, bitWidth));
    const int storage = pricerStorageBytes(bitWidth);
    const double header =
        headerBytes[storage == 1 ? 0 : storage == 2 ? 1 : storage == 4 ? 2 : 3];
    const double sampleRows = static_cast<double>(values.size());
    const double streamRows =
        static_cast<double>(std::max<size_t>(fullCount, values.size()));
    // Scaled by streamRows / sampleRows afterwards, so the header term is
    // charged once per stream.
    const double bits = 8.0 *
        (std::max(bytes - header, 0.0) + header * sampleRows / streamRows);
    auto& stats = sectionPricerStats();
    stats.calls.fetch_add(1, std::memory_order_relaxed);
    stats.nanos.fetch_add(
        static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start)
                .count()),
        std::memory_order_relaxed);
    return bits;
  };
  cfg.sectionSizePricerName = std::string(
                                  graph == OpenZLPricerGraph::kNimble
                                      ? "openzl_nimble"
                                      : "openzl_select_numeric") +
      (amortiseHeader ? "" : "_noamort");
}

} // namespace facebook::nimble::mlidc

#endif // NIMBLE_ENABLE_EXPERIMENTAL_ENCODINGS
