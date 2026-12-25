/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>

#define __global__
#define __device__
#define __local__
#define _global_ptr_

struct MockRegion {
    const void *ptr;
    std::size_t bytes;
};

struct MockWorker {
    unsigned cluster, core, clusters, cores;
    unsigned reads, writes;
    std::size_t read_bytes, write_bytes;
};

extern MockWorker worker;
extern MockRegion read_regions[2], write_regions[2];

inline unsigned cluster_id() { return worker.cluster; }
inline unsigned core_id() { return worker.core; }
inline unsigned cluster_num() { return worker.clusters; }
inline unsigned core_num() { return worker.cores; }

inline void check_dma(const void *global, const void *local, std::size_t bytes, const MockRegion (&regions)[2]) {
    const auto address = reinterpret_cast<std::uintptr_t>(global);
    assert(bytes && bytes % 64 == 0 && address % 64 == 0);
    assert(reinterpret_cast<std::uintptr_t>(local) % 64 == 0);
    for (const auto &region : regions) {
        const auto base = reinterpret_cast<std::uintptr_t>(region.ptr);
        if (address >= base && bytes <= region.bytes && address - base <= region.bytes - bytes) return;
    }
    assert(false && "DMA crossed an authorized region");
}

inline void GM2LM(const void *global, void *local, std::size_t bytes) {
    check_dma(global, local, bytes, read_regions);
    std::memcpy(local, global, bytes);
    ++worker.reads;
    worker.read_bytes += bytes;
}

inline void LM2GM(const void *local, void *global, std::size_t bytes) {
    check_dma(global, local, bytes, write_regions);
    std::memcpy(global, local, bytes);
    ++worker.writes;
    worker.write_bytes += bytes;
}
