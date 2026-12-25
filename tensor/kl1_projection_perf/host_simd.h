#pragma once
#include "../kl1_projection_simd/host.h"
#define LM2GM host_perf_store

inline void LM2GM(const void *src, void *dst, std::size_t bytes) {
    assert(bytes == K2RT_PERF_OUTPUT_ROWS * sizeof(float) && reinterpret_cast<std::uintptr_t>(src) % 64 == 0);
    assert(host_geometry.y.contains(dst, bytes));
    ++host_geometry.writes;
    std::memcpy(dst, src, bytes);
}

inline void _x256_vvmul_ls(const float *lhs, const float *rhs, float *out) {
    assert((reinterpret_cast<std::uintptr_t>(lhs) | reinterpret_cast<std::uintptr_t>(rhs) |
            reinterpret_cast<std::uintptr_t>(out)) % 32 == 0 && lhs != out && rhs != out);
    for (unsigned lane = 0; lane < 8; ++lane) out[lane] = lhs[lane] * rhs[lane];
}
