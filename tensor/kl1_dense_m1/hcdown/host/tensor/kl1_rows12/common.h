/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include <cassert>
#include <cstdint>
#include <cstring>

#define ROWS_INLINE static inline
#define ROWS_LOCAL alignas(64)
#define _global_ptr_
#define __global__

namespace rows12 {
struct Span { uintptr_t start; unsigned bytes; };
inline unsigned lane = 0;
inline unsigned calls_read_w = 0, calls_read_x = 0, calls_write = 0;
inline Span w{}, x{}, y{};
inline unsigned *read_hits = nullptr, *write_hits = nullptr;
static inline unsigned worker() { return lane; }
static inline unsigned word(float x) {
    unsigned bits;
    std::memcpy(&bits,&x,4);
    return bits;
}
static inline float value(unsigned bits) {
    float x;
    std::memcpy(&x,&bits,4);
    return x;
}
template<class T> static inline bool aperture(T *p, unsigned bytes) {
    return p && !(reinterpret_cast<uintptr_t>(p) & 63) && bytes && !(bytes & 63);
}
static inline bool within(Span span, const void *src, unsigned n) {
    const auto start = reinterpret_cast<uintptr_t>(src);
    return start >= span.start && n <= span.bytes && start - span.start <= span.bytes - n;
}
}

static inline void GM2LM(const void *src, void *dst, unsigned bytes) {
    assert(rows12::aperture(src,bytes) && rows12::aperture(dst,bytes));
    if (rows12::within(rows12::w,src,bytes)) {
        const auto offset = reinterpret_cast<uintptr_t>(src)-rows12::w.start;
        for (unsigned i = 0; i < bytes/64; ++i) ++rows12::read_hits[offset/64+i];
        ++rows12::calls_read_w;
    } else {
        assert(reinterpret_cast<uintptr_t>(src) == rows12::x.start && bytes == rows12::x.bytes);
        ++rows12::calls_read_x;
    }
    std::memcpy(dst,src,bytes);
}

static inline void LM2GM(const void *src, void *dst, unsigned bytes) {
    assert(rows12::aperture(src,bytes) && rows12::aperture(dst,bytes));
    assert(rows12::within(rows12::y,dst,bytes));
    const auto offset = reinterpret_cast<uintptr_t>(dst)-rows12::y.start;
    for (unsigned i = 0; i < bytes/64; ++i) ++rows12::write_hits[offset/64+i];
    ++rows12::calls_write;
    std::memcpy(dst,src,bytes);
}
