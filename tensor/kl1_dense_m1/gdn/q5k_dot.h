/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#ifndef GDN_INLINE
#define GDN_INLINE static inline
#endif

namespace gdn {
constexpr unsigned k = 2048, blocks = 8, tile = 16;
constexpr unsigned wblock = 176, xblock = 320, raw_xblock = 292;
constexpr unsigned wtbytes = tile*wblock, xbytes = blocks*xblock;

GDN_INLINE unsigned word(float value) {
    unsigned bits;
    __builtin_memcpy(&bits, &value, 4);
    return bits;
}

GDN_INLINE float fp32(unsigned bits) {
    float value;
    __builtin_memcpy(&value, &bits, 4);
    return value;
}

GDN_INLINE unsigned u16(const unsigned char *p) {
    return p[0] | (static_cast<unsigned>(p[1]) << 8);
}

GDN_INLINE int s8(unsigned v) { return static_cast<int>(v ^ 128U) - 128; }
GDN_INLINE int s16(unsigned v) { return static_cast<int>(v ^ 32768U) - 32768; }

GDN_INLINE bool gain_valid(unsigned bits) {
    const unsigned mag = bits & 0x7fffffffU;
    return mag == 0 || (mag >= 0x33800000U && mag <= 0x47800000U);
}

GDN_INLINE float half_finite(unsigned bits) {
    const unsigned mag = bits & 0x7fffU, sign = (bits & 0x8000U) << 16;
    const unsigned value = mag < 1024U ? word(fp32(0x3f000000U | mag) - 0.5f)
                                       : 0x38000000U + (mag << 13);
    return fp32(value | sign);
}

struct Moments { int dot; int offset; };

// w has the Q5_K metadata and high bits in GGUF order. The low nibbles
// have their sign bits flipped so they can be consumed as q_low - 8.
GDN_INLINE Moments moments(const unsigned char *w, const unsigned char *x) {
    Moments sum{0, 0};
    for (unsigned g = 0; g < 8; ++g) {
        const unsigned i = g & 3U;
        const unsigned sw = w[4+i], mw = w[8+i], tail = w[12+i];
        const unsigned scale = g < 4 ? sw & 63U : (tail & 15U) | ((sw >> 6) << 4);
        const unsigned minimum = g < 4 ? mw & 63U : (tail >> 4) | ((mw >> 6) << 4);
        const auto *low = w + 48 + 32*(g >> 1);
        const auto *q8 = x + 4 + 32*g;
        const unsigned shift = (g & 1U)*4;
        const int sum_x = s16(u16(x + 260 + g*4)) + s16(u16(x + 262 + g*4));
        int low_dot = 0, high_dot = 0;
        for (unsigned lane = 0; lane < 32; ++lane) {
            const int q = s8(q8[lane]);
            const unsigned nibble = (low[lane] >> shift) & 15U;
            const unsigned high = (w[16 + lane] >> g) & 1U;
            low_dot += (static_cast<int>(nibble ^ 8U) - 8)*q;
            high_dot += static_cast<int>(high)*q;
        }
        sum.dot += static_cast<int>(scale)*(low_dot + 8*sum_x + 16*high_dot);
        sum.offset += static_cast<int>(minimum)*sum_x;
    }
    return sum;
}

GDN_INLINE float apply_block(float acc, const unsigned char *w, float gain, Moments sum) {
    const float a = half_finite(u16(w))*gain;
    const float b = half_finite(u16(w + 2))*gain;
    const float dot = a*static_cast<float>(sum.dot);
    const float offset = b*static_cast<float>(sum.offset);
    return acc + (dot - offset);
}
}  // namespace gdn
