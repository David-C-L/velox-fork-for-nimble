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

#ifdef NIMBLE_ENABLE_EXPERIMENTAL_ENCODINGS

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <iostream>
#include <string>
#include <vector>

#include <gflags/gflags.h>

#include "velox/dwio/nimble/encodings/benchmarks/ml_id_compression/Axes.h"
#include "velox/dwio/nimble/encodings/benchmarks/ml_id_compression/BenchCommon.h"
#include "velox/dwio/nimble/encodings/benchmarks/ml_id_compression/CachePolicy.h"
#include "velox/dwio/nimble/encodings/benchmarks/ml_id_compression/DriverSweep.h"
#include "velox/dwio/nimble/encodings/benchmarks/ml_id_compression/ElemType.h"
#include "velox/dwio/nimble/encodings/benchmarks/ml_id_compression/GatherTraceGen.h"
#include "velox/dwio/nimble/encodings/benchmarks/ml_id_compression/HuffmanProbe.h"
#include "velox/dwio/nimble/encodings/benchmarks/ml_id_compression/MeasureLoop.h"
#include "velox/dwio/nimble/encodings/benchmarks/ml_id_compression/StorageBacking.h"

DEFINE_int32(selectivity_steps, 8, "Steps in the selectivity axis");
DEFINE_int32(run_length_steps, 6, "Steps in the run-length axis");
DEFINE_string(cache_state, "hot", "hot | cold-payload | cold-all");
DEFINE_bool(dry_run, false, "Print sweep plan and exit");
DEFINE_string(
    selectivity_values,
    "",
    "Explicit selectivity ladder, comma separated, e.g. "
    "0.001,0.01,0.05,0.10,0.33,0.66,1.0. Empty keeps the linear axis built "
    "from --selectivity_steps.\n"
    "A linear axis spends most of its cells where nothing happens. Measured "
    "on snowflake, the run-length axis spans 60.45x at selectivity 0.05 (1.8 "
    "to 107.0 Meps) and 1.01x at selectivity 1.0: small gathers carry all the "
    "nuance and large ones coalesce, so the ladder wants to be dense at the "
    "bottom rather than evenly spaced.");
DEFINE_string(
    run_length_values,
    "",
    "Explicit run-length ladder, comma separated. Empty keeps the log axis "
    "built from --run_length_steps.");

DEFINE_string(
    mlidc_storage_dir,
    "",
    "Directory on local storage to serve each target's encoded payload from "
    "(StorageBacking.h). Empty, the default, reads from memory. When set, "
    "every cell is measured cold from the device instead of hot: the payload "
    "is written to a file there and mapped over its own addresses, and each "
    "timed gather starts with the file's page cache dropped. The target's "
    "open state (view indexes, streams a view decodes on open) stays in "
    "memory, as a reader keeps an open column.");
DEFINE_string(
    mlidc_storage_io_bytes,
    "4096,65536,1048576",
    "With --mlidc_storage_dir, the I/O sizes of the planned-read rows: the "
    "pages a gather touches (found by one untimed cold gather) are read ahead "
    "in aligned blocks of this many bytes before the gather runs. The "
    "fault-driven rows (one page per fault, and the device's read-ahead "
    "window) are always measured.");
DEFINE_string(
    mlidc_storage_span_gap_bytes,
    "",
    "With --mlidc_storage_dir, adds span-read rows (span-<gap>) for targets "
    "whose reader can name the bytes a gather loads without decoding "
    "(EncodingView::appendReadSpans): inside the timed gather, after the "
    "open, the reader computes each stream's byte spans from the range list "
    "and its stored indexes, merges spans closer than this many bytes into "
    "one contiguous read, and requests all of them before reading. A "
    "comma-separated list of gaps; empty, the default, adds no rows.");
DEFINE_bool(
    mlidc_huffman_probe,
    false,
    "Prints, for every Huffman stream of at least 10,000 symbols nested in "
    "each target that builds an open state, its symbol count, alphabet size "
    "and longest code, and the decode time per symbol of the reference "
    "decoder and of huffman::Decoder (bulk, range reads of 64, 1,024 and "
    "16,384 symbols, point reads). The gather cells still run.");
DEFINE_bool(
    mlidc_storage_open,
    false,
    "With --mlidc_storage_dir, rebuild the target's open state (view indexes, "
    "streams a view decodes on open) from the device inside every timed "
    "gather, as a reader that opens the column cold; false keeps it in "
    "memory. Rows carry the suffix +open.");
DEFINE_string(
    mlidc_storage_interleave_rows,
    "",
    "With --mlidc_storage_dir, comma-separated window sizes in rows for the "
    "ispan-<rows> modes: the span read's requests are issued window by window "
    "in row order (each window's spans in file order) instead of all in file "
    "order, so the device returns bytes in the order a row-major decode "
    "consumes them. Span gap: the first --mlidc_storage_span_gap_bytes value.");
DEFINE_int32(
    mlidc_storage_iters,
    3,
    "With --mlidc_storage_dir, cold timed gathers per row; the median is "
    "reported.");

namespace facebook::nimble::mlidc {
namespace {

// Comma-separated unsigned integers, e.g. --mlidc_storage_io_bytes.
std::vector<uint64_t> parseIntegerList(const std::string& text) {
  std::vector<uint64_t> values;
  size_t start{0};
  while (start < text.size()) {
    const size_t end = std::min(text.find(',', start), text.size());
    if (end > start) {
      values.push_back(std::stoull(text.substr(start, end - start)));
    }
    start = end + 1;
  }
  return values;
}

std::vector<nimble::RowRange> toRanges(const GatherTrace& t) {
  std::vector<nimble::RowRange> ranges;
  ranges.reserve(t.ranges.size());
  for (const auto& r : t.ranges)
    ranges.emplace_back(
        static_cast<uint32_t>(r.begin), static_cast<uint32_t>(r.end));
  return ranges;
}

} // namespace
} // namespace facebook::nimble::mlidc

#include <sstream>

constexpr std::string_view kDriver = "bench_decode_gather";

namespace facebook::nimble::mlidc {
namespace {

// The whole driver body, templated on the element type. main() picks the
// type from --mlidc_dtype and dispatches here.
template <typename Elem>
int runBenchmark() {
  constexpr size_t kElemSize = sizeof(Elem);

  const uint32_t n = static_cast<uint32_t>(FLAGS_mlidc_rows);
  const size_t iters = static_cast<size_t>(FLAGS_mlidc_iters);
  const uint64_t seed = static_cast<uint64_t>(FLAGS_mlidc_seed);

  CacheState cacheState{};
  if (!parseCacheState(FLAGS_cache_state, cacheState)) {
    std::cerr << "Unknown --cache_state: " << FLAGS_cache_state
              << " (expected hot|cold-payload|cold-all)\n";
    return 1;
  }

  // An explicit ladder overrides the generated axis, kept as an override
  // rather than a new default so a run without the flags stays reproducible.
  const auto parseDoubles = [](const std::string& text) {
    std::vector<double> out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (!item.empty()) {
        out.push_back(std::stod(item));
      }
    }
    return out;
  };
  const auto parseSizes = [](const std::string& text) {
    std::vector<size_t> out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (!item.empty()) {
        out.push_back(static_cast<size_t>(std::stoull(item)));
      }
    }
    return out;
  };

  auto selectivityAxis = parseDoubles(FLAGS_selectivity_values);
  if (selectivityAxis.empty()) {
    selectivityAxis =
        linSpaced(0.05, 1.0, static_cast<size_t>(FLAGS_selectivity_steps));
  }
  auto runLengthAxis = parseSizes(FLAGS_run_length_values);
  if (runLengthAxis.empty()) {
    runLengthAxis = logSpaced(
        1,
        std::max<size_t>(1, n / 4),
        static_cast<size_t>(FLAGS_run_length_steps));
  }

  auto contextOrNull =
      makeSweepContext<Elem>(/*withOpenZL=*/true, cacheState, n);
  if (!contextOrNull.has_value()) {
    return 1;
  }
  const auto& context = *contextOrNull;

  std::cout << "bench_decode_gather: " << context.encoders.size()
            << " encoders x " << context.datasets.size() << " datasets, N=" << n
            << ", selectivity_steps=" << selectivityAxis.size()
            << ", run_length_steps=" << runLengthAxis.size()
            << ", iters=" << iters
            << ", cache=" << cacheStateName(context.cacheState) << "\n  "
            << context.topology.describe() << "\n\n";

  if (FLAGS_dry_run) {
    std::cout << "Encoders:\n";
    for (const auto& e : context.encoders)
      std::cout << "  " << e.name << "\n";
    std::cout << "Datasets:\n";
    for (const auto& d : context.datasets)
      std::cout << "  " << d.name << "\n";
    return 0;
  }

  std::vector<std::string> csvColumns = {
      "driver",
      "dtype",
      "dataset",
      "encoding",
      "family",
      "variant",
      "inventory",
      "transform",
      "input_order",
      "is_sequential",
      "N",
      "seed",
      "cache_state",
      "evict_method",
      "evict_ns",
      "payload_bytes",
      "compression_ratio",
      "iterations",
      "warmup",
      "selectivity",
      "run_length",
      "selectivity_achieved",
      "range_count",
      "selected_rows",
      "gap_model",
      "time_ns",
      "time_p90_ns",
      "time_min_ns",
      "gather_Meps",
      "skipped",
      "validated",
      "storage_mode",
      "io_bytes",
      "storage_read_bytes",
      "footprint_bytes",
      "file_bytes"};
  appendAccessColumns(csvColumns);
  std::string csvPath = FLAGS_mlidc_output_csv.empty()
      ? "bench_decode_gather.csv"
      : FLAGS_mlidc_output_csv;
  CsvResultWriter csv(csvPath, csvColumns);
  if (!FLAGS_mlidc_output_manifest.empty())
    writeRunManifest(FLAGS_mlidc_output_manifest);

  std::vector<Elem> sink(n, Elem{});
  ValidationLedger ledger;
  MeasureSpec spec;
  spec.iterations = iters;
  spec.warmup = 2;

  for (const auto& ds : context.datasets) {
    auto data = ds.generate(n, seed);

    for (const auto& enc : context.encoders) {
      auto target = makeTargetOrSkip<Elem>(enc, data, csv, kDriver, ds.name);
      if (target == nullptr) {
        continue;
      }
      if (FLAGS_mlidc_huffman_probe && target->buildsAccessStructure()) {
        probeHuffmanStreams(*target, ds.name + " " + enc.name);
      }

      // Block codecs decompress everything per read; cap their iterations so
      // the sweep finishes in reasonable time.
      const MeasureSpec encSpec = specFor(
          spec,
          target->readPath(),
          static_cast<size_t>(FLAGS_mlidc_block_codec_iters));

      const size_t payloadBytes = target->payloadSize();

      ValidationReference<Elem> reference;
      if (ledger.enabled() &&
          !ledger.check(enc.name, ds.name, "reference", [&] {
            return ValidationReference<Elem>::build(
                *target, enc, data, reference);
          })) {
        writeValidationFailureRow<Elem>(csv, kDriver, ds.name, enc, [] {});
        continue;
      }

      auto cell = makeCellCache<Elem>(
          context.cacheState,
          context.topology,
          *target,
          std::span<std::byte>(
              reinterpret_cast<std::byte*>(sink.data()),
              static_cast<size_t>(n) * kElemSize));

      // Measured once per encoder rather than per cell: the build does not
      // depend on which gather runs against it, and every cell reports it so
      // the gather time can be read with or without construction.
      const auto build = measureAccessStructureBuild<Elem>(
          encSpec, cell.controller, cell.targets, *target);

      // Payload served from local storage: written once per target, after the
      // open state is built, so only payload reads reach the device.
      std::optional<StorageBacking> backing;
      if (!FLAGS_mlidc_storage_dir.empty()) {
        const auto buffers = target->internalBuffers();
        if (!buffers.empty()) {
          std::string file = FLAGS_mlidc_storage_dir + "/" + ds.name + "__" +
              enc.name + ".bin";
          std::replace(file.begin() + FLAGS_mlidc_storage_dir.size() + 1,
                       file.end(), '/', '_');
          backing = StorageBacking::back(buffers[0], file, /*minPages=*/2);
        }
        if (!backing.has_value()) {
          std::cerr << "  [storage] " << enc.name
                    << ": payload under two pages, skipped\n";
          continue;
        }
        // The open alone, cold: every page evicted, then the open state
        // rebuilt. Printed, not a CSV row.
        if (FLAGS_mlidc_storage_open && target->buildsAccessStructure()) {
          std::vector<int64_t> openTimes;
          for (int i = 0; i < 5; ++i) {
            target->discardAccessStructure();
            backing->advise(MADV_RANDOM);
            backing->evict();
            const uint64_t before = StorageBacking::processReadBytes();
            const auto t0 = std::chrono::steady_clock::now();
            target->buildAccessStructure();
            const auto t1 = std::chrono::steady_clock::now();
            openTimes.push_back(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                    .count());
            if (i == 4) {
              std::sort(openTimes.begin(), openTimes.end());
              std::cout << "  [storage-open] " << ds.name << " " << enc.name
                        << " cold_open_ms=" << openTimes[2] / 1e6
                        << " read_bytes="
                        << StorageBacking::processReadBytes() - before << "\n";
            }
          }
        }
      }

      for (double sigma : selectivityAxis) {
        for (size_t rl : runLengthAxis) {
          GatherAccessParams p{
              .start = 0,
              .span = n,
              .selectivity = sigma,
              .runLength = rl,
              .gapModel = GapModel::UniformDeterministic,
              .seed = seed};
          auto trace = buildGatherTrace(n, p);
          if (trace.selectedRows == 0)
            continue;
          auto ranges = toRanges(trace);
          const auto setCellColumns = [&] {
            csv.set("selectivity", sigma);
            csv.set("run_length", static_cast<int64_t>(rl));
            csv.set("selectivity_achieved", trace.selectivityAchieved);
            csv.set("range_count", static_cast<int64_t>(trace.rangeCount));
            csv.set("selected_rows", static_cast<int64_t>(trace.selectedRows));
            csv.set("gap_model", std::string(gapModelName(p.gapModel)));
          };
          const std::string cellName =
              fmt::format("selectivity={} run_length={}", sigma, rl);
          // The gather this cell times, over the same range list, before
          // timing and again on the output of its last timed iteration.
          if (ledger.enabled() &&
              !ledger.check(enc.name, ds.name, cellName, [&] {
                return validateGather<Elem>(
                    *target, reference.values(), ranges);
              })) {
            writeValidationFailureRow<Elem>(
                csv, kDriver, ds.name, enc, setCellColumns);
            continue;
          }

          if (backing.has_value()) {
            const bool reopen =
                FLAGS_mlidc_storage_open && target->buildsAccessStructure();
            // Set for a span-read mode: the gap below which spans merge.
            std::optional<size_t> spanGap;
            // Set for an ispan mode: rows per request window.
            size_t interleaveRows = 0;
            std::vector<nimble::RowRange> windowRanges;
            std::vector<std::pair<const char*, size_t>> spans;
            size_t spanReads = 0;
            size_t spanBytes = 0;
            const auto gatherOnce = [&] {
              if (reopen) {
                target->discardAccessStructure();
                target->buildAccessStructure();
              }
              if (spanGap.has_value() && interleaveRows > 0) {
                spanReads = 0;
                spanBytes = 0;
                size_t next = 0;
                const uint32_t end = ranges.back().endRow;
                for (uint32_t w = ranges.front().startRow / interleaveRows *
                         interleaveRows;
                     w < end;
                     w += interleaveRows) {
                  const uint32_t wEnd = static_cast<uint32_t>(
                      std::min<uint64_t>(end, uint64_t{w} + interleaveRows));
                  windowRanges.clear();
                  while (next < ranges.size() && ranges[next].startRow < wEnd) {
                    const uint32_t from = std::max(ranges[next].startRow, w);
                    const uint32_t to = std::min(ranges[next].endRow, wEnd);
                    if (from < to) {
                      windowRanges.push_back({from, to});
                    }
                    if (ranges[next].endRow > wEnd) {
                      break;
                    }
                    ++next;
                  }
                  if (windowRanges.empty()) {
                    continue;
                  }
                  spans.clear();
                  target->readSpans(windowRanges, spans);
                  spanReads += backing->prefetchSpans(spans, *spanGap);
                  for (const auto& span : spans) {
                    spanBytes += span.second;
                  }
                }
              } else if (spanGap.has_value()) {
                spans.clear();
                target->readSpans(ranges, spans);
                spanReads = backing->prefetchSpans(spans, *spanGap);
                spanBytes = 0;
                for (const auto& span : spans) {
                  spanBytes += span.second;
                }
              }
              target->skipThenMaterialize(ranges, sink.data());
            };
            // The pages this gather touches, from one cold untimed gather
            // that reads one page per fault.
            backing->advise(MADV_RANDOM);
            backing->evict();
            gatherOnce();
            const auto footprint = backing->residentPages();
            const size_t footprintBytes = backing->pageSize() *
                static_cast<size_t>(
                    std::count(footprint.begin(), footprint.end(), true));
            struct StorageMode {
              std::string name;
              int advice;
              size_t ioBytes;
              size_t interleaveRows = 0;
            };
            std::vector<StorageMode> modes{
                {"fault-page", MADV_RANDOM, backing->pageSize()},
                {"fault-readahead", MADV_NORMAL, 0},
            };
            for (const auto ioBytes : parseIntegerList(
                     FLAGS_mlidc_storage_io_bytes)) {
              modes.push_back(
                  {"planned-" + std::to_string(ioBytes),
                   MADV_RANDOM,
                   static_cast<size_t>(ioBytes)});
            }
            // Span reads, for targets that can name their bytes.
            if (target->readSpans(ranges, spans)) {
              for (const auto gap : parseIntegerList(
                       FLAGS_mlidc_storage_span_gap_bytes)) {
                modes.push_back(
                    {"span-" + std::to_string(gap),
                     MADV_RANDOM,
                     static_cast<size_t>(gap)});
              }
              const auto gaps =
                  parseIntegerList(FLAGS_mlidc_storage_span_gap_bytes);
              for (const auto rows :
                   parseIntegerList(FLAGS_mlidc_storage_interleave_rows)) {
                modes.push_back(
                    {"ispan-" + std::to_string(rows),
                     MADV_RANDOM,
                     static_cast<size_t>(gaps.empty() ? 0 : gaps.front()),
                     static_cast<size_t>(rows)});
              }
            }
            for (const auto& mode : modes) {
              backing->advise(mode.advice);
              spanGap = mode.name.rfind("span-", 0) == 0 ||
                      mode.interleaveRows > 0
                  ? std::optional<size_t>{mode.ioBytes}
                  : std::nullopt;
              interleaveRows = mode.interleaveRows;
              std::vector<int64_t> times;
              std::vector<int64_t> readBytes;
              for (int i = 0; i < FLAGS_mlidc_storage_iters; ++i) {
                backing->evict();
                poisonOutput<Elem>(
                    std::span<Elem>(sink.data(), trace.selectedRows));
                const uint64_t before = StorageBacking::processReadBytes();
                const auto t0 = std::chrono::steady_clock::now();
                if (mode.name.rfind("planned-", 0) == 0) {
                  backing->prefetch(footprint, mode.ioBytes);
                }
                gatherOnce();
                const auto t1 = std::chrono::steady_clock::now();
                readBytes.push_back(static_cast<int64_t>(
                    StorageBacking::processReadBytes() - before));
                times.push_back(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        t1 - t0)
                        .count());
              }
              if (ledger.enabled() &&
                  !ledger.check(
                      enc.name, ds.name, cellName + " " + mode.name, [&] {
                        return checkGatherOutput<Elem>(
                            std::span<const Elem>(
                                sink.data(), trace.selectedRows),
                            reference.values(),
                            ranges);
                      })) {
                writeValidationFailureRow<Elem>(
                    csv, kDriver, ds.name, enc, setCellColumns);
                continue;
              }
              if (spanGap.has_value()) {
                std::cout << "  [span] " << ds.name << " " << enc.name << " "
                          << cellName << " spans=" << spans.size()
                          << " named_bytes=" << spanBytes
                          << " requests=" << spanReads << "\n";
              }
              const auto timing = summarize(times);
              const auto reads = summarize(readBytes);
              csv.beginRow();
              setIdentityColumns<Elem>(csv, kDriver, ds.name, enc);
              csv.set("N", static_cast<int64_t>(n));
              csv.set("seed", static_cast<int64_t>(seed));
              csv.set("cache_state", std::string("storage"));
              setPayloadColumns(csv, payloadBytes, context.rawBytes());
              setCellColumns();
              csv.set("iterations", static_cast<int64_t>(times.size()));
              csv.set("time_ns", timing.median_ns);
              csv.set("time_min_ns", timing.min_ns);
              csv.set("time_p90_ns", timing.p90_ns);
              csv.set(
                  "gather_Meps",
                  timing.median_ns > 0
                      ? static_cast<double>(trace.selectedRows) /
                          static_cast<double>(timing.median_ns) * 1e3
                      : 0.0);
              csv.set(
                  "storage_mode",
                  FLAGS_mlidc_storage_open ? mode.name + "+open" : mode.name);
              csv.set("io_bytes", static_cast<int64_t>(mode.ioBytes));
              csv.set("storage_read_bytes", reads.median_ns);
              csv.set("footprint_bytes", static_cast<int64_t>(footprintBytes));
              csv.set("file_bytes", static_cast<int64_t>(backing->length()));
              csv.set("skipped", int64_t{0});
              csv.set("validated", ledger.enabled() ? int64_t{1} : int64_t{0});
              csv.endRow();
            }
            continue;
          }

          poisonOutput<Elem>(std::span<Elem>(sink.data(), trace.selectedRows));
          auto result = measure(encSpec, cell.controller, cell.targets, [&]() {
            target->skipThenMaterialize(ranges, sink.data());
          });

          if (ledger.enabled() &&
              !ledger.check(enc.name, ds.name, cellName + " timed output", [&] {
                return checkGatherOutput<Elem>(
                    std::span<const Elem>(sink.data(), trace.selectedRows),
                    reference.values(),
                    ranges);
              })) {
            writeValidationFailureRow<Elem>(
                csv, kDriver, ds.name, enc, setCellColumns);
            continue;
          }

          const double timeNs = static_cast<double>(result.time.median_ns);
          const double meps = timeNs > 0.0
              ? static_cast<double>(trace.selectedRows) / timeNs * 1e3
              : 0.0;

          csv.beginRow();
          setIdentityColumns<Elem>(csv, kDriver, ds.name, enc);
          csv.set("N", static_cast<int64_t>(n));
          csv.set("seed", static_cast<int64_t>(seed));
          setCacheColumns(csv, cell.controller, result);
          setPayloadColumns(csv, payloadBytes, context.rawBytes());
          setMeasureColumns(csv, encSpec);
          setCellColumns();
          setTimingColumns(csv, result);
          csv.set("gather_Meps", meps);
          setAccessColumns<Elem>(
              csv, *target, build.time.median_ns, result.time.median_ns);
          csv.set("skipped", int64_t{0});
          csv.set("validated", ledger.enabled() ? int64_t{1} : int64_t{0});
          csv.endRow();
        }
      }
      csv.flush();
    }
  }

  std::cout << "Results written to: " << csvPath << "\n";
  return ledger.exitCode();
}

} // namespace
} // namespace facebook::nimble::mlidc

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  facebook::velox::memory::MemoryManager::initialize({});
  using namespace facebook::nimble::mlidc;
  return dispatchElemType(
      parseElemDataType(FLAGS_mlidc_dtype),
      [&]<typename T>() { return runBenchmark<T>(); });
}

#else

#include <iostream>
int main() {
  std::cerr
      << "bench_decode_gather requires NIMBLE_ENABLE_EXPERIMENTAL_ENCODINGS\n";
  return 1;
}

#endif
