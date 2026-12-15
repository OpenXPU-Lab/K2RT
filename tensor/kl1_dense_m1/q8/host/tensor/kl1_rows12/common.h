/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include <cstdint>
#include <cstring>

#define ROWS_INLINE static inline
#define ROWS_LOCAL alignas(64)
#define _global_ptr_
#define __global__

namespace rows12 {
inline unsigned lane = 0;
inline unsigned calls_read = 0, calls_write = 0;
inline unsigned read_bytes = 0, write_bytes = 0;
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
}

static inline void GM2LM(const void *src, void *dst, unsigned bytes) {
    ++rows12::calls_read;
    rows12::read_bytes += bytes;
    std::memcpy(dst,src,bytes);
}

static inline void LM2GM(const void *src, void *dst, unsigned bytes) {
    ++rows12::calls_write;
    rows12::write_bytes += bytes;
    std::memcpy(dst,src,bytes);
}
