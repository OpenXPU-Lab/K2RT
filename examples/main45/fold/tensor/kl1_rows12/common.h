/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#ifdef K2RT_ROWS12_HOST
#include "../kl1_encoder/host.h"
#else
#include <xpu/kernel/cluster_header.h>
#endif

#define ROWS_INLINE static __device__ __attribute__((always_inline)) inline
#define ROWS_LOCAL __local__ __attribute__((aligned(64)))

namespace rows12 {

constexpr unsigned stride = 128, add = 1, rms = 2, relu = 4;
constexpr unsigned invalid_fp32 = 1, norm_overflow = 2;
constexpr unsigned max_rows = 32, bias = 32;

ROWS_INLINE unsigned worker() {
    const unsigned cluster = cluster_id(), lane = core_id();
    if (cluster_num() != 4 || core_num() != 16 || cluster >= 4 || lane >= 16) return 64;
    return lane * 4 + cluster;
}

template<class T> ROWS_INLINE bool aperture(_global_ptr_ T *ptr, unsigned size) {
    const unsigned long long address = reinterpret_cast<unsigned long long>(ptr);
#ifdef K2RT_ROWS12_HOST
    return address && !(address & 63U) && size && !(size & 63U);
#else
    const unsigned lo = static_cast<unsigned>(address);
    return address && !(address >> 36) && size && !(size & 63U) && !(lo & 63U) && lo <= 0xffffffffU - (size - 1U);
#endif
}

ROWS_INLINE unsigned word(float x) {
    unsigned bits;
    __builtin_memcpy(&bits, &x, 4);
    return bits;
}

ROWS_INLINE float value(unsigned bits) {
    float x;
    __builtin_memcpy(&x, &bits, 4);
    return x;
}

ROWS_INLINE bool finite(unsigned x) { return (x & 0x7f800000U) != 0x7f800000U; }

ROWS_INLINE unsigned shift_right_jam(unsigned x, unsigned bits) {
    if (bits == 0) return x;
    if (bits >= 31) return x != 0;
    return (x >> bits) | (static_cast<unsigned>(x << (32U-bits)) != 0);
}

// The native add can flush tiny operands or results. Keep the ordinary FP32
// command on normal rows and round the gradual-underflow cases with integers.
ROWS_INLINE float add_rows(unsigned aw, unsigned bw) {
    unsigned am = aw & 0x7fffffffU, bm = bw & 0x7fffffffU;
    if (!am || !bm) return value(am ? aw : bm ? bw : aw & bw);
    const bool same = ((aw ^ bw) >> 31) == 0;
    if (am >= 0x00800000U && bm >= 0x00800000U && (same || am >= 0x0c800000U || bm >= 0x0c800000U))
        return value(aw) + value(bw);
    unsigned sign = aw & 0x80000000U;
    if (am < bm) {
        const unsigned small = am;
        am = bm;
        bm = small;
        sign = bw & 0x80000000U;
    }
    unsigned ea = am >> 23, eb = bm >> 23;
    unsigned a = ((am & 0x007fffffU) | (ea ? 0x00800000U : 0)) << 3;
    unsigned b = ((bm & 0x007fffffU) | (eb ? 0x00800000U : 0)) << 3;
    ea = ea ? ea : 1;
    eb = eb ? eb : 1;
    b = shift_right_jam(b,ea-eb);
    unsigned z = same ? a+b : a-b;
    if (!z) return 0.0f;
    if (z >= 0x08000000U) {
        z = (z >> 1) | (z & 1U);
        ++ea;
    } else {
        while (ea > 1 && z < 0x04000000U) {
            z <<= 1;
            --ea;
        }
    }
    const unsigned fraction = z & 7U;
    z >>= 3;
    z += fraction > 4 || (fraction == 4 && (z & 1U));
    if (z >= 0x01000000U) {
        z >>= 1;
        ++ea;
    }
    if (ea >= 255) return value(sign | 0x7f800000U);
    return value(sign | ((z >= 0x00800000U ? ea : 0) << 23) | (z & 0x007fffffU));
}

// Use the FP32 significand to distinguish exact half-away ties before clamping.
ROWS_INLINE unsigned encode(float x, int shift) {
    const unsigned bits = word(x), sign = bits >> 31, mag = bits & 0x7fffffffU;
    const int exp = static_cast<int>(mag >> 23), right = shift + (exp ? 150 - exp : 149);
    const unsigned sig = (mag & 0x7fffffU) | (exp ? 0x800000U : 0);
    if (right > 24) return 0;
    const unsigned rail = 127U + sign;
    const unsigned rounded = right < 0 ? rail : right == 0 ? sig : (sig + (1U << (right - 1))) >> right;
    const unsigned q = rounded < rail ? rounded : rail;
    return (sign ? 0U-q : q) & 255U;
}

}
