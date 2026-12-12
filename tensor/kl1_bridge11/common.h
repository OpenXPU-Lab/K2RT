/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <xpu/kernel/cluster_header.h>

namespace bridge11 {

#define BRIDGE_INLINE static __device__ __attribute__((always_inline)) inline
#define BRIDGE_LOCAL __local__ __attribute__((aligned(64)))

constexpr unsigned a4_flag = 1;
constexpr unsigned compact_flag = 2;
constexpr unsigned relu_flag = 4;
constexpr unsigned max_stride = 1U << 25;

BRIDGE_INLINE bool geometry(unsigned m, unsigned k, unsigned stride, unsigned flags) {
    return m > 0 && m <= 32 && k >= 32 && k <= 1024 && !(k & 31U) &&
           stride >= k && stride <= max_stride && !(stride & 127U) &&
           m * (k >> 5) <= 64 && !(flags & ~7U);
}

template<typename T>
BRIDGE_INLINE bool aperture(_global_ptr_ T *ptr, unsigned bytes) {
    const unsigned long long address = reinterpret_cast<unsigned long long>(ptr);
    const unsigned low = static_cast<unsigned>(address);
    return address && (address >> 36) == 0 && !(low & 63U) && low <= 0xffffffffU - (bytes - 1);
}

BRIDGE_INLINE unsigned worker() {
    const unsigned clusters = cluster_num(), cores = core_num();
    const unsigned cluster = cluster_id(), core = core_id();
    if (clusters != 4 || cores != 16 || cluster >= 4 || core >= 16) return 64;
    return cluster * 16 + core;
}

BRIDGE_INLINE unsigned extent(unsigned groups, unsigned pitch, unsigned bytes_per_row) {
    return ((groups - 1) * pitch + 32) * bytes_per_row;
}

BRIDGE_INLINE bool nonfinite(unsigned value) {
    return (value & 0x7f800000U) == 0x7f800000U;
}

// Convert the IEEE significand directly to retain the exact half-integer.
BRIDGE_INLINE unsigned rounded(unsigned magnitude, int shift) {
    const int exponent = static_cast<int>(magnitude >> 23);
    const unsigned significand = (magnitude & 0x007fffffU) | (exponent ? 0x00800000U : 0);
    const int right = shift + (exponent ? 150 - exponent : 149);
    if (right > 24) return 0;
    if (right < 0) return 128;
    if (right == 0) return significand;
    return (significand + (1U << (right - 1))) >> right;
}

template<unsigned bits>
BRIDGE_INLINE bool encode(const unsigned *input, unsigned *output, int shift, bool relu) {
    constexpr unsigned lanes = 32 / bits;
    constexpr unsigned words = 32 / lanes;
    constexpr unsigned positive = (1U << (bits - 1)) - 1;
    constexpr unsigned mask = (1U << bits) - 1;
    bool bad = false;
    for (unsigned i = 0; i < words; ++i) {
        unsigned packed = 0;
        for (unsigned j = 0; j < lanes; ++j) {
            const unsigned raw = input[i * lanes + j];
            const unsigned sign = raw >> 31;
            unsigned q = 0;
            if (nonfinite(raw)) {
                bad = true;
            } else if (!relu || !sign) {
                const unsigned amount = rounded(raw & 0x7fffffffU, shift);
                const unsigned bound = positive + sign;
                q = amount < bound ? amount : bound;
                if (sign) q = 0U - q;
            }
            packed |= (q & mask) << (j * bits);
        }
        output[i] = packed;
    }
    if (bad)
        for (unsigned i = 0; i < words; ++i) output[i] = 0;
    return bad;
}

}
