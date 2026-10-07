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
#include <cmath>
#include <cstdint>
#include <iostream>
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

/// --mlidc_sis_openzl_pricing=best_of: prices each section as the cheaper of
/// the nimble pricer above (raw) and the section encoded by section selection
/// with its streams compressed by the same OpenZL compressor (encoded).
inline constexpr std::string_view kOpenZLBestOf{"best_of"};

/// Parses --mlidc_sis_openzl_pricing. Empty, "off" and "best_of" (installed
/// by installOpenZLBestOfPricer instead) give nullopt.
inline std::optional<OpenZLPricerGraph> parseOpenZLPricerGraph(
    const std::string& name) {
  if (name.empty() || name == "off" || name == kOpenZLBestOf) {
    return std::nullopt;
  }
  if (name == "nimble") {
    return OpenZLPricerGraph::kNimble;
  }
  NIMBLE_CHECK(
      name == "select_numeric",
      "--mlidc_sis_openzl_pricing must be off, nimble, select_numeric or "
      "best_of: {}",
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

/// What a section's sampled values encode to under section selection, with
/// every stream compressed by Nimble's OpenZL compressor: the bytes and the
/// encoding selection picked for the section itself.
struct EncodedSectionBytes {
  size_t bytes{0};
  EncodingType encoding{EncodingType::Trivial};
};

/// Narrows `values` to U, as SubIntSplit stores a section, and encodes them
/// exactly as the realNested write path encodes a section: the nested policy
/// BenchEncodingSelectionPolicy hands a SubIntSplit section (realNested
/// selection, OpenZL on every stream, --mlidc_sis_allowed_encodings and
/// --mlidc_sis_withdraw_nested_encodings honoured), the section options the
/// encoder passes, and EncodingFactory::encode, as encodeNested does.
template <typename U>
EncodedSectionBytes encodedSectionBytes(
    std::span<const uint64_t> values,
    const Encoding::Options& sectionOptions) {
  std::vector<U> narrowed(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    narrowed[i] = static_cast<U>(values[i]);
  }
  const std::span<const U> data(narrowed.data(), narrowed.size());
  BenchEncodingSelectionPolicy<uint64_t> parent{
      CompressionType::OpenZL, /*realNestedSelection=*/true};
  auto policy = std::unique_ptr<EncodingSelectionPolicy<U>>(
      static_cast<EncodingSelectionPolicy<U>*>(
          parent
              .template create<U>(
                  EncodingType::SubIntSplit, NestedEncodingIdentifier{0})
              .release()));
  // Selects and encodes as EncodingSelection::encodeNested does.
  Buffer buffer{pricerPool()};
  const auto encoded = EncodingFactory::encode<U>(
      std::move(policy), data, buffer, sectionOptions);
  return {encoded.size(), EncodingPrefix::encodingType(encoded)};
}

inline EncodedSectionBytes encodedSectionBytesAt(
    std::span<const uint64_t> values,
    int bitWidth,
    const Encoding::Options& sectionOptions) {
  switch (pricerStorageBytes(bitWidth)) {
    case 1:
      return encodedSectionBytes<uint8_t>(values, sectionOptions);
    case 2:
      return encodedSectionBytes<uint16_t>(values, sectionOptions);
    case 4:
      return encodedSectionBytes<uint32_t>(values, sectionOptions);
    default:
      return encodedSectionBytes<uint64_t>(values, sectionOptions);
  }
}

/// How the encoded option's fixed bytes (encoding headers, one OpenZL frame
/// per stream, a dictionary that has stopped growing) are told apart from
/// the bytes that grow with the rows.
enum class EncodedHeaderModel {
  /// No fixed part: the sample's whole encoding (all its streams, compressed)
  /// is scaled to the stream, as every closed-form price is. The default.
  kScale,
  /// Encoded at the whole sample and at its first half: a + b * rows through
  /// both points, a (clamped to [0, min of the two]) charged once per stream
  /// and the rest scaled. A variant: an encoding whose sample bytes grow
  /// sublinearly (a dictionary, runs, deltas that repeat within the sample's
  /// blocks) gets a large a and is badly underpriced at full length.
  kAffine,
};

inline EncodedHeaderModel parseEncodedHeaderModel(const std::string& name) {
  if (name == "affine") {
    return EncodedHeaderModel::kAffine;
  }
  NIMBLE_CHECK(
      name == "scale",
      "--mlidc_sis_openzl_best_of_encoded_header must be scale or affine: {}",
      name);
  return EncodedHeaderModel::kScale;
}

/// Installs the best-of pricer on `cfg` (--mlidc_sis_openzl_pricing=best_of):
/// each candidate section is priced as the cheaper of
///   raw      the nimble pricer above, exactly as installOpenZLSectionPricer
///            builds it (Arm B's price), and
///   encoded  encodedSectionBytesAt on the same sample values, its fixed
///            bytes separated from the per-row ones by `headerModel`,
/// and the plan records which won (SectionPlan::storeRaw), so the encoder
/// stores raw-priced sections Trivial and selects the rest as usual.
/// `options` and `tuning` give the section options the encoder passes
/// (sectionEncodingOptions); `amortiseHeader` is the raw pricer's.
inline void installOpenZLBestOfPricer(
    subintsplit::SelectorConfig& cfg,
    const Encoding::Options& options,
    const subintsplit::TuningConfig& tuning,
    bool amortiseHeader,
    EncodedHeaderModel headerModel) {
  subintsplit::SelectorConfig rawConfig;
  installOpenZLSectionPricer(
      rawConfig, OpenZLPricerGraph::kNimble, amortiseHeader);
  auto raw = std::move(rawConfig.sectionSizePricer);
  const Encoding::Options sectionOptions =
      subintsplit::sectionEncodingOptions(options, tuning);
  cfg.sectionSizePricer = {};
  cfg.sectionChoicePricer =
      [raw = std::move(raw), sectionOptions, headerModel](
          std::span<const uint64_t> values,
          int bitWidth,
          size_t fullCount) -> subintsplit::SectionChoice {
    // Counts this cell's call and times the raw price itself.
    const double rawBits = raw(values, bitWidth, fullCount);
    const auto start = std::chrono::steady_clock::now();
    const auto whole = encodedSectionBytesAt(values, bitWidth, sectionOptions);
    const double wholeBytes = static_cast<double>(whole.bytes);
    double fixedBytes = 0.0;
    if (headerModel == EncodedHeaderModel::kAffine && values.size() >= 2) {
      const double halfBytes = static_cast<double>(
          encodedSectionBytesAt(
              values.first(values.size() / 2), bitWidth, sectionOptions)
              .bytes);
      fixedBytes = std::clamp(
          2.0 * halfBytes - wholeBytes,
          0.0,
          std::min(halfBytes, wholeBytes));
    }
    const double sampleRows = static_cast<double>(values.size());
    const double streamRows =
        static_cast<double>(std::max<size_t>(fullCount, values.size()));
    // Scaled by streamRows / sampleRows afterwards, so the fixed part is
    // charged once per stream.
    const double encodedBits = 8.0 *
        ((wholeBytes - fixedBytes) + fixedBytes * sampleRows / streamRows);
    sectionPricerStats().nanos.fetch_add(
        static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start)
                .count()),
        std::memory_order_relaxed);
    if (rawBits <= encodedBits) {
      return {
          .sizeBits = rawBits,
          .encoding = EncodingType::Trivial,
          .storeRaw = true};
    }
    return {
        .sizeBits = encodedBits, .encoding = whole.encoding, .storeRaw = false};
  };
  cfg.sectionSizePricerName = std::string("openzl_best_of") +
      (amortiseHeader ? "" : "_noamort") +
      (headerModel == EncodedHeaderModel::kAffine ? "_encaffine" : "");
}

/// Prints each plan the encoder is about to write, one line per plan:
/// "[sis-plan] frame=<0|1> <start>-<end>:raw|enc(<sample pick>)~<bytes>;...".
/// enc(...) names the encoding selection picked on the planner sample; the
/// encoding written is the full column's own selection (see the dump).
/// ~<bytes> is the planner's estimate of the section's full-stream bytes
/// (SectionPlan::sizeCostBits / 8); 0 for a replayed plan.
inline void installPlanPrinter(subintsplit::SelectorConfig& cfg) {
  cfg.planObserver = [](std::span<const subintsplit::SectionPlan> plan,
                        bool rowFrame) {
    std::string line;
    for (const auto& section : plan) {
      line += (line.empty() ? "" : ";") + std::to_string(section.bitStart) +
          "-" + std::to_string(section.bitEnd) + ":" +
          (section.storeRaw
               ? std::string("raw")
               : "enc(" + std::string(nimble::toString(section.encoding)) +
                   ")") +
          "~" +
          std::to_string(
              static_cast<uint64_t>(std::llround(section.sizeCostBits / 8.0)));
    }
    std::cout << "  [sis-plan] frame=" << (rowFrame ? 1 : 0) << " " << line
              << "\n";
  };
}

} // namespace facebook::nimble::mlidc

#endif // NIMBLE_ENABLE_EXPERIMENTAL_ENCODINGS
