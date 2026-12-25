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
inline unsigned read_state = 0, read_packet = 0, write_state = 0, write_y = 0;
inline unsigned packet_bytes = 0;
inline Span si{}, packet{}, so{}, y{};
inline unsigned *in_hits = nullptr, *out_hits = nullptr, *y_hits = nullptr;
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
template<class T> static inline bool aperture(T *p,unsigned bytes) {
    return p && !(reinterpret_cast<uintptr_t>(p) & 63) && bytes && !(bytes & 63);
}
static inline bool within(Span span,const void *p,unsigned bytes) {
    const auto start = reinterpret_cast<uintptr_t>(p);
    return start >= span.start && bytes <= span.bytes && start-span.start <= span.bytes-bytes;
}
static inline void hit(Span span,const void *p,unsigned bytes,unsigned *sectors) {
    const auto offset = reinterpret_cast<uintptr_t>(p)-span.start;
    for (unsigned i = 0; i < bytes/64; ++i) ++sectors[offset/64+i];
}
}

static inline void GM2LM(const void *src,void *dst,unsigned bytes) {
    assert(rows12::aperture(src,bytes) && rows12::aperture(dst,bytes));
    if (rows12::within(rows12::si,src,bytes)) {
        ++rows12::read_state;
        rows12::hit(rows12::si,src,bytes,rows12::in_hits);
    } else {
        assert(rows12::within(rows12::packet,src,bytes));
        ++rows12::read_packet;
        rows12::packet_bytes += bytes;
    }
    std::memcpy(dst,src,bytes);
}

static inline void LM2GM(const void *src,void *dst,unsigned bytes) {
    assert(rows12::aperture(src,bytes) && rows12::aperture(dst,bytes));
    if (rows12::within(rows12::so,dst,bytes)) {
        ++rows12::write_state;
        rows12::hit(rows12::so,dst,bytes,rows12::out_hits);
    } else {
        assert(rows12::within(rows12::y,dst,bytes));
        ++rows12::write_y;
        rows12::hit(rows12::y,dst,bytes,rows12::y_hits);
    }
    std::memcpy(dst,src,bytes);
}
