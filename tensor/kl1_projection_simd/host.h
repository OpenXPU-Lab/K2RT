#pragma once
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>

#define __device__
#define __global__
#define __local__
#define _global_ptr_

struct HostRegion {
    const void *base;
    std::size_t size;
    bool contains(const void *ptr, std::size_t bytes) const {
        const auto a = reinterpret_cast<std::uintptr_t>(base);
        const auto p = reinterpret_cast<std::uintptr_t>(ptr);
        return p >= a && bytes <= size && p - a <= size - bytes && (p - a) % 64 == 0;
    }
};
struct HostGeometry {
    unsigned cluster, core;
    HostRegion w, x, y;
    std::size_t reads, writes;
};
extern thread_local HostGeometry host_geometry;

inline unsigned cluster_num() { return 4; }
inline unsigned core_num() { return 16; }
inline unsigned cluster_id() { return host_geometry.cluster; }
inline unsigned core_id() { return host_geometry.core; }

inline void GM2LM(const void *src, void *dst, std::size_t bytes) {
    assert(bytes && bytes % 64 == 0 && reinterpret_cast<std::uintptr_t>(dst) % 64 == 0);
    assert(host_geometry.w.contains(src, bytes) || host_geometry.x.contains(src, bytes));
    ++host_geometry.reads;
    std::memcpy(dst, src, bytes);
}

inline void LM2GM(const void *src, void *dst, std::size_t bytes) {
    assert(bytes == 128 && reinterpret_cast<std::uintptr_t>(src) % 64 == 0);
    assert(host_geometry.y.contains(dst, bytes));
    ++host_geometry.writes;
    std::memcpy(dst, src, bytes);
}

inline void _x256_svmul_ls(float lhs, const float *rhs, float *out) {
    assert((reinterpret_cast<std::uintptr_t>(rhs) | reinterpret_cast<std::uintptr_t>(out)) % 32 == 0 && rhs != out);
    for (unsigned lane = 0; lane < 8; ++lane) out[lane] = lhs * rhs[lane];
}

inline void _x256_vvadd_ls(const float *lhs, const float *rhs, float *out) {
    assert((reinterpret_cast<std::uintptr_t>(lhs) | reinterpret_cast<std::uintptr_t>(rhs) |
            reinterpret_cast<std::uintptr_t>(out)) % 32 == 0 && lhs != out && rhs != out);
    for (unsigned lane = 0; lane < 8; ++lane) out[lane] = lhs[lane] + rhs[lane];
}
