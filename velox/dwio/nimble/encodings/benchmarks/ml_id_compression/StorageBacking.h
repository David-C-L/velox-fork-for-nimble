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
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

// Serves a target's encoded payload from a file on local storage instead of
// memory, so a gather reads from the device. The payload's page-aligned
// interior is written to a file and mapped over the same addresses
// (MAP_PRIVATE | MAP_FIXED), so every target reads it unchanged through its
// own pointers. Evicting drops the mapping's pages and the file's page cache,
// and the next read faults each page in from the device. Up to one page at
// each end of the payload stays in memory.

namespace facebook::nimble::mlidc {

/// One payload served from a file.
class StorageBacking {
 public:
  /// Writes `payload`'s page-aligned interior to `path` and maps it over the
  /// payload's own addresses. Returns nullopt when the interior is shorter
  /// than `minPages` pages, which leaves the payload in memory.
  static std::optional<StorageBacking> back(
      std::span<const std::byte> payload,
      const std::string& path,
      size_t minPages) {
    const auto page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    const auto begin = reinterpret_cast<uintptr_t>(payload.data());
    const auto end = begin + payload.size();
    const uintptr_t alignedBegin = (begin + page - 1) / page * page;
    const uintptr_t alignedEnd = end / page * page;
    if (alignedEnd <= alignedBegin ||
        (alignedEnd - alignedBegin) / page < minPages) {
      return std::nullopt;
    }
    StorageBacking backing;
    backing.page_ = page;
    backing.length_ = alignedEnd - alignedBegin;
    backing.address_ = reinterpret_cast<void*>(alignedBegin);
    backing.path_ = path;
    {
      std::ofstream out(path, std::ios::binary | std::ios::trunc);
      out.write(
          reinterpret_cast<const char*>(alignedBegin),
          static_cast<std::streamsize>(backing.length_));
      if (!out) {
        throw std::runtime_error("StorageBacking: cannot write " + path);
      }
    }
    backing.fd_ = ::open(path.c_str(), O_RDONLY);
    if (backing.fd_ < 0) {
      throw std::runtime_error("StorageBacking: cannot open " + path);
    }
    ::fsync(backing.fd_);
    void* mapped = ::mmap(
        backing.address_,
        backing.length_,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_FIXED,
        backing.fd_,
        0);
    if (mapped != backing.address_) {
      throw std::runtime_error("StorageBacking: cannot map " + path);
    }
    return backing;
  }

  /// Sets the kernel's read-ahead policy for faults on the mapping:
  /// MADV_RANDOM reads one page per fault, MADV_NORMAL the device's
  /// read-ahead window.
  void advise(int advice) const {
    ::madvise(address_, length_, advice);
  }

  /// Drops the mapping's pages and the file's page cache, so the next read of
  /// any page goes to the device.
  void evict() const {
    ::madvise(address_, length_, MADV_DONTNEED);
    ::posix_fadvise(fd_, 0, static_cast<off_t>(length_), POSIX_FADV_DONTNEED);
  }

  /// Pages of the mapping currently resident.
  std::vector<bool> residentPages() const {
    const size_t numPages = length_ / page_;
    std::vector<unsigned char> resident(numPages);
    ::mincore(address_, length_, resident.data());
    std::vector<bool> out(numPages);
    for (size_t i = 0; i < numPages; ++i) {
      out[i] = (resident[i] & 1) != 0;
    }
    return out;
  }

  /// Starts asynchronous reads, at `ioBytes` granularity, of every aligned
  /// block of the file that contains one of `pages`.
  void prefetch(const std::vector<bool>& pages, size_t ioBytes) const {
    const size_t pagesPerBlock = std::max<size_t>(1, ioBytes / page_);
    size_t lastBlock = SIZE_MAX;
    for (size_t i = 0; i < pages.size(); ++i) {
      if (!pages[i] || i / pagesPerBlock == lastBlock) {
        continue;
      }
      lastBlock = i / pagesPerBlock;
      const size_t offset = lastBlock * pagesPerBlock * page_;
      const size_t bytes = std::min(pagesPerBlock * page_, length_ - offset);
      ::posix_fadvise(
          fd_,
          static_cast<off_t>(offset),
          static_cast<off_t>(bytes),
          POSIX_FADV_WILLNEED);
    }
  }

  /// Bytes the file-backed part of the payload spans.
  size_t length() const {
    return length_;
  }

  size_t pageSize() const {
    return page_;
  }

  /// Bytes this process has caused to be read from storage, from
  /// /proc/self/io; 0 where it is unavailable.
  static uint64_t processReadBytes() {
    std::ifstream io("/proc/self/io");
    std::string key;
    uint64_t value{0};
    while (io >> key >> value) {
      if (key == "read_bytes:") {
        return value;
      }
    }
    return 0;
  }

 private:
  void* address_{nullptr};
  size_t length_{0};
  size_t page_{4096};
  int fd_{-1};
  std::string path_;
};

} // namespace facebook::nimble::mlidc
