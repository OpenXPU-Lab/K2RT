#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

#define __global__
#define __device__
#define __local__
#define _global_ptr_

struct HostGeometry { unsigned cluster, core, clusters, cores; };
struct HostRegion { const void *data; std::size_t bytes; };
struct HostTraffic { std::size_t reads, writes, read_bytes, write_bytes; };
extern HostGeometry geometry;
extern HostTraffic traffic;
extern std::vector<HostRegion> readable, writable;

inline unsigned cluster_id() { return geometry.cluster; }
inline unsigned core_id() { return geometry.core; }
inline unsigned cluster_num() { return geometry.clusters; }
inline unsigned core_num() { return geometry.cores; }

inline void check_dma(const void *p, std::size_t bytes, const std::vector<HostRegion> &regions) {
    const auto address = reinterpret_cast<std::uintptr_t>(p);
    assert(bytes && bytes % 64 == 0 && address % 64 == 0);
    for (const auto &region : regions) {
        const auto start = reinterpret_cast<std::uintptr_t>(region.data);
        if (address >= start && bytes <= region.bytes && address - start <= region.bytes - bytes) return;
    }
    assert(false && "DMA crossed an authorized region");
}

inline void GM2LM(const void *global, void *local, std::size_t bytes) {
    check_dma(global, bytes, readable);
    assert(reinterpret_cast<std::uintptr_t>(local) % 64 == 0);
    std::memcpy(local, global, bytes);
    ++traffic.reads;
    traffic.read_bytes += bytes;
}

inline void LM2GM(const void *local, void *global, std::size_t bytes) {
    check_dma(global, bytes, writable);
    assert(reinterpret_cast<std::uintptr_t>(local) % 64 == 0);
    std::memcpy(global, local, bytes);
    ++traffic.writes;
    traffic.write_bytes += bytes;
}

inline void _x256_vvadd_ls(const float *a, const float *b, float *out) {
    for (unsigned i = 0; i < 8; ++i) out[i] = a[i] + b[i];
}
