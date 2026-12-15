/* SPDX-License-Identifier: Apache-2.0 */
#include "pack.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using B = unsigned char;
constexpr unsigned blocks = 8, groups = 64, tile = 32, n = K2RT44_W13EW_N;
constexpr size_t gp = size_t(n) * groups * 2, bp = size_t(n) * blocks * 2;

unsigned ieee_half(unsigned x) {
    if (!x) return 0;
    const float f = float(x);
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return (((bits >> 23) & 255U) - 112U) * 1024 + ((bits >> 13) & 1023U);
}
unsigned get_half(const B *ptr) { return ptr[0] + unsigned(ptr[1]) * 256; }
void set_half(B *ptr, unsigned h) {
    ptr[0] = static_cast<B>(h);
    ptr[1] = static_cast<B>(h >> 8);
}
}  // namespace

int main() {
    std::vector<B> raw(K2RT44_W13EW_RAW_BYTES);
    std::vector<B> low(K2RT44_W13EW_LOW_BYTES + 64, 0xad);
    std::vector<B> meta(K2RT44_W13EW_METADATA_BYTES + 64, 0xbc);
    constexpr unsigned finite_halves[] = {0,32768,1,0x83ff,0x0400,0xbc00,0x3c00,0x7bff};
    for (unsigned i = 0; i < n * blocks; ++i) {
        auto *p = raw.data() + i * 144;
        set_half(p, finite_halves[(i + i / 8) % 8]);
        set_half(p + 2, finite_halves[(i * 7 + i / 16) % 8]);
        for (unsigned j = 4; j < 144; ++j) p[j] = static_cast<B>(i * 127 + j * 59);
    }
    assert(k2rt44_pack_q4k_w13_ew(raw.data(),raw.size(),low.data(),K2RT44_W13EW_LOW_BYTES,
                                 meta.data(),K2RT44_W13EW_METADATA_BYTES) == 0);
    for (unsigned row = 0; row < n; ++row) {
        const unsigned t = row / tile, lane = row % tile;
        for (unsigned b = 0; b < blocks; ++b) {
            const auto *src = raw.data() + (row * blocks + b) * 144;
            const size_t at = ((t * blocks + b) * tile + lane) * 2;
            assert(get_half(meta.data() + 2 * gp + at) == get_half(src));
            assert(get_half(meta.data() + 2 * gp + bp + at) == get_half(src + 2));
            for (unsigned g = 0; g < 8; ++g) {
                const unsigned i = g % 4;
                const unsigned scale = g < 4 ? src[4+i] % 64 : src[12+i] % 16 + src[4+i] / 64 * 16;
                const unsigned minimum = g < 4 ? src[8+i] % 64 : src[12+i] / 16 + src[8+i] / 64 * 16;
                const unsigned panel = (t * groups + b * 8 + g);
                const size_t group_at = (panel * tile + lane) * 2;
                assert(get_half(meta.data() + group_at) == ieee_half(scale));
                assert(get_half(meta.data() + gp + group_at) == ieee_half(minimum));
                for (unsigned j = 0; j < 16; ++j) {
                    const auto *codes = src + 16 + (g / 2) * 32;
                    const unsigned shift = (g % 2) * 4;
                    const unsigned a = (codes[2*j] >> shift) & 15U, z = (codes[2*j+1] >> shift) & 15U;
                    assert(low[(panel * 16 + j)*32 + lane] == ((a | (z << 4)) ^ 0x88U));
                }
            }
        }
    }
    for (unsigned i = 0; i < 64; ++i) {
        assert(low[K2RT44_W13EW_LOW_BYTES + i] == 0xad);
        assert(meta[K2RT44_W13EW_METADATA_BYTES + i] == 0xbc);
    }
    const auto original_low = low, original_meta = meta;
    assert(k2rt44_pack_q4k_w13_ew(raw.data(),raw.size()-1,low.data(),K2RT44_W13EW_LOW_BYTES,
                                 meta.data(),K2RT44_W13EW_METADATA_BYTES) == -1);
    assert(k2rt44_pack_q4k_w13_ew(raw.data(),raw.size(),low.data(),K2RT44_W13EW_LOW_BYTES,
                                 low.data()+64,K2RT44_W13EW_METADATA_BYTES) == -1);
    set_half(raw.data()+raw.size()-144, 0x7c00);
    assert(k2rt44_pack_q4k_w13_ew(raw.data(),raw.size(),low.data(),K2RT44_W13EW_LOW_BYTES,
                                 meta.data(),K2RT44_W13EW_METADATA_BYTES) == -1);
    assert(low == original_low && meta == original_meta);
    std::puts("W13 EW pack mock passed exact four-plane and low layout, edge halves, and unchanged rejected outputs");
}
