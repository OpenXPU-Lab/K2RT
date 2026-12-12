#pragma once
#include "../kl1_projection_simd/host.h"
#include <vector>

#define GM2LM activation_host_read
#define LM2GM activation_host_write

extern thread_local std::vector<HostRegion> activation_reads, activation_writes;

inline void activation_host_read(const void *src, void *dst, std::size_t bytes) {
    assert(bytes && bytes % 64 == 0 && reinterpret_cast<std::uintptr_t>(dst) % 64 == 0);
    for (const auto &region : activation_reads) {
        if (region.contains(src, bytes)) {
            std::memcpy(dst, src, bytes);
            return;
        }
    }
    assert(false);
}

inline void activation_host_write(const void *src, void *dst, std::size_t bytes) {
    assert(bytes && bytes % 64 == 0 && reinterpret_cast<std::uintptr_t>(src) % 64 == 0);
    for (const auto &region : activation_writes) {
        if (region.contains(dst, bytes)) {
            std::memcpy(dst, src, bytes);
            return;
        }
    }
    assert(false);
}
