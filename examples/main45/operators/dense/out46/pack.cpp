/* SPDX-License-Identifier: MIT
 *
 * Adapted from q6_pack in Kunlun K200 src/q6-k.inc, SHA-256
 * e5d38d6d7aca61de37126b3ab17da0cae3c233cb04a857e9213f77cd03bb7682.
 * The fixed-shape variant retains the community K16 W8 and F32 scale
 * ordering, exposes the planes in separate caller-owned buffers and
 * validates the complete input before writing either plane.
 *
 * MIT License
 *
 * Copyright (c) 2026 Deelon
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#include "pack.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace {
using Byte = unsigned char;
constexpr unsigned block_size = 256, block_bytes = 210, subgroup_size = 16, tile_size = 32;
constexpr unsigned blocks = K2RT44_Q6_OUT_K / block_size;
constexpr unsigned groups = K2RT44_Q6_OUT_K / subgroup_size;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "Q6_K on-chip scales require IEEE binary32");
static_assert(K2RT44_Q6_OUT_RAW_BYTES == K2RT44_Q6_OUT_N * blocks * block_bytes);
static_assert(K2RT44_Q6_OUT_W_BYTES == K2RT44_Q6_OUT_N * K2RT44_Q6_OUT_K);
static_assert(K2RT44_Q6_OUT_SCALE_BYTES == K2RT44_Q6_OUT_N * groups * sizeof(float));

bool disjoint(const void *a, size_t na, const void *b, size_t nb) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x && y && na <= UINTPTR_MAX - x && nb <= UINTPTR_MAX - y &&
           (x < y ? y - x >= na : x - y >= nb);
}
unsigned read_half(const Byte *p) { return p[0] | (unsigned(p[1]) << 8); }
int read_s8(Byte value) { return int(value ^ 128U) - 128; }
float finite_half(unsigned fp16) {
    const unsigned e = (fp16 >> 10) & 31;
    const float magnitude = std::ldexp(float((fp16 & 1023U) + (e ? 1024 : 0)), e ? int(e) - 25 : -24);
    return fp16 & 32768U ? -magnitude : magnitude;
}
void put_f32(Byte *dst, float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    for (unsigned i = 0; i < 4; ++i) dst[i] = static_cast<Byte>(bits >> (i * 8));
}
}  // namespace

extern "C" int32_t k2rt44_pack_q6k_out_onchip(const void *raw, size_t raw_bytes, void *w, size_t w_bytes,
                                              void *scale, size_t scale_bytes) {
    if (raw_bytes != K2RT44_Q6_OUT_RAW_BYTES || w_bytes != K2RT44_Q6_OUT_W_BYTES ||
        scale_bytes != K2RT44_Q6_OUT_SCALE_BYTES ||
        !disjoint(raw, raw_bytes, w, w_bytes) || !disjoint(raw, raw_bytes, scale, scale_bytes) ||
        !disjoint(w, w_bytes, scale, scale_bytes)) return -1;

    const auto *src = static_cast<const Byte *>(raw);
    for (size_t at = 208; at < raw_bytes; at += block_bytes)
        if ((read_half(src + at) & 0x7c00U) == 0x7c00U) return -1;

    auto *weights = static_cast<Byte *>(w);
    auto *scales = static_cast<Byte *>(scale);
    for (unsigned row = 0; row < K2RT44_Q6_OUT_N; ++row) {
        const unsigned tile = row / tile_size, row_lane = row % tile_size;
        for (unsigned block = 0; block < blocks; ++block) {
            const auto *input = src + (row * blocks + block) * block_bytes;
            const float d = finite_half(read_half(input + 208));
            for (unsigned sub = 0; sub < 16; ++sub) {
                const size_t panel = tile * groups + block * 16 + sub;
                put_f32(scales + (panel * tile_size + row_lane) * sizeof(float),
                        d * read_s8(input[192 + sub]));
                for (unsigned lane = 0; lane < subgroup_size; ++lane) {
                    const unsigned index = sub * subgroup_size + lane;
                    const unsigned half = index / 128, column = index % 32, quarter = (index / 32) % 4;
                    const unsigned packed = input[half * 64 + (quarter % 2) * 32 + column];
                    const unsigned low = quarter < 2 ? packed & 15U : packed >> 4;
                    const unsigned high = (input[128 + half * 32 + column] >> (quarter * 2)) & 3U;
                    const auto centered = static_cast<Byte>(int(low + (high << 4)) - 32);
                    weights[(panel * subgroup_size + lane) * tile_size + row_lane] = centered;
                }
            }
        }
    }
    return 0;
}
