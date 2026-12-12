/* SPDX-License-Identifier: Apache-2.0 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

enum { A4 = 1, COMPACT = 2, RELU = 4 };

/* Match the bridge's half-away rule using the original IEEE FP32 word. */
static unsigned quantize(uint32_t word, unsigned shift, unsigned bits, unsigned flags) {
    unsigned negative = word >> 31;
    if (negative && (flags & RELU)) return 0;
    unsigned exponent = (word >> 23) & 255;
    unsigned significand = (word & 0x7fffffu) | (exponent ? 0x800000u : 0);
    int right = (int)shift + (exponent ? 150 - (int)exponent : 149);
    unsigned magnitude;
    if (right > 24) magnitude = 0;
    else if (right < 0) magnitude = 128;
    else if (right == 0) magnitude = significand;
    else magnitude = (significand + (1u << (right - 1))) >> right;
    unsigned bound = (1u << (bits - 1)) - 1 + negative;
    if (magnitude > bound) magnitude = bound;
    return (negative ? 0u - magnitude : magnitude) & ((1u << bits) - 1);
}

int k2rt_control(const float *src, uint8_t *dst, unsigned m, unsigned k,
                 unsigned stride, unsigned shift, unsigned flags) {
    if (!src || !dst || m < 1 || m > 32 || k < 32 || k > 1024 || k % 32 ||
        m * (k / 32) > 64 || stride < k || stride > (1u << 25) || stride % 128 ||
        shift > 30 || flags > 7) return 1;

    unsigned groups = k / 32;
    unsigned pitch = (flags & COMPACT) ? (m + 3) & ~3u : 32;
    unsigned bits = (flags & A4) ? 4 : 8;
    unsigned row_bytes = 4 * bits;
    size_t extent = ((groups - 1) * pitch + 32) * row_bytes;
    memset(dst, 0, extent);
    for (unsigned group = 0; group < groups; ++group) {
        for (unsigned row = 0; row < m; ++row) {
            const uint8_t *input = (const uint8_t *)src + ((size_t)row * stride + group * 32) * 4;
            uint8_t *output = dst + (group * pitch + row) * row_bytes;
            for (unsigned col = 0; col < 32; ++col) {
                uint32_t word;
                memcpy(&word, input + col * 4, sizeof(word));
                if ((word & 0x7f800000u) == 0x7f800000u) {
                    memset(dst, 0, extent);
                    return 2;
                }
                unsigned code = quantize(word, shift, bits, flags);
                if (bits == 8) output[col] = (uint8_t)code;
                else output[col / 2] |= (uint8_t)(code << (4 * (col % 2)));
            }
        }
    }
    return 0;
}
