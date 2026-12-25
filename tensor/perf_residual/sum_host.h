#pragma once
#include "../kl1_projection_simd/host.h"

#define GM2LM residual_mock_read
#define LM2GM residual_mock_write

struct SumBuffers {
    HostRegion a, b, c, d, out;
    std::size_t loads, stores;
};
extern thread_local SumBuffers sum_buffers;

inline void residual_mock_read(const void *src, void *dst, std::size_t bytes) {
    assert(bytes && bytes % 64 == 0 && reinterpret_cast<std::uintptr_t>(dst) % 64 == 0);
    assert(sum_buffers.a.contains(src, bytes) || sum_buffers.b.contains(src, bytes) ||
           sum_buffers.c.contains(src, bytes) || sum_buffers.d.contains(src, bytes));
    std::memcpy(dst, src, bytes);
    ++sum_buffers.loads;
}

inline void residual_mock_write(const void *src, void *dst, std::size_t bytes) {
    assert(bytes && bytes % 64 == 0 && reinterpret_cast<std::uintptr_t>(src) % 64 == 0);
    assert(sum_buffers.out.contains(dst, bytes));
    std::memcpy(dst, src, bytes);
    ++sum_buffers.stores;
}
