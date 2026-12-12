#pragma once
#include "../kl1_projection_simd/host.h"
#include <array>

#define GM2LM crt_mock_read
#define LM2GM crt_mock_write

struct CrtBuffers {
    std::array<HostRegion, 6> input;
    HostRegion output;
    std::size_t reads, stores;
};
extern thread_local CrtBuffers crt_buffers;

inline void crt_mock_read(const void *src, void *dst, std::size_t bytes) {
    assert(bytes && bytes % 64 == 0 && reinterpret_cast<std::uintptr_t>(dst) % 64 == 0);
    bool contained = false;
    for (const auto &view : crt_buffers.input) contained |= view.contains(src, bytes);
    assert(contained);
    std::memcpy(dst, src, bytes);
    ++crt_buffers.reads;
}

inline void crt_mock_write(const void *src, void *dst, std::size_t bytes) {
    assert(bytes && bytes % 64 == 0 && reinterpret_cast<std::uintptr_t>(src) % 64 == 0);
    assert(crt_buffers.output.contains(dst, bytes));
    std::memcpy(dst, src, bytes);
    ++crt_buffers.stores;
}
