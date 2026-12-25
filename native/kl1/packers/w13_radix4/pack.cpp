/* SPDX-License-Identifier: Apache-2.0 */
#include "pack.h"
#include <array>

namespace {
using Byte = uint8_t;
constexpr size_t width = 32, raw_block = 176, panel_bytes = 512;

constexpr uint16_t integer_half(unsigned n) {
    if (!n) return 0;
    unsigned e = 0;
    for (unsigned q = n; q > 1; q >>= 1) ++e;
    return static_cast<uint16_t>(((15 + e) << 10) | ((n - (1U << e)) << (10 - e)));
}

constexpr auto decode_table() {
    std::array<int8_t, 0x5400> t{};
    for (auto &x : t) x = -1;
    for (unsigned i = 0; i < 64; ++i) t[integer_half(i)] = static_cast<int8_t>(i);
    return t;
}
constexpr auto decode = decode_table();

uint16_t rd(const Byte *p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
void wr(Byte *p, uint16_t h) {
    p[0] = static_cast<Byte>(h);
    p[1] = static_cast<Byte>(h >> 8);
}
bool finite_half(uint16_t h) { return (h & 0x7c00) != 0x7c00; }
bool canonical_int(uint16_t h) { return h < decode.size() && decode[h] >= 0; }
bool disjoint(uintptr_t a, size_t a_size, uintptr_t b, size_t b_size) {
    return a < b ? b - a >= a_size : a - b >= b_size;
}

bool valid(uint32_t k, uint32_t n, const void *raw, size_t rn, const void *w, size_t wn,
           const void *meta, size_t mn) {
    if (!((k == 2048 && n == 12288) || (k == 4096 && n == 2048))) return false;
    const size_t blocks = static_cast<size_t>(n) * (k / 256);
    if (rn != blocks * raw_block || wn != static_cast<size_t>(n) * k || mn != blocks * 36)
        return false;
    const auto r = reinterpret_cast<uintptr_t>(raw), v = reinterpret_cast<uintptr_t>(w);
    const auto m = reinterpret_cast<uintptr_t>(meta);
    return r && v && m && rn <= UINTPTR_MAX - r && wn <= UINTPTR_MAX - v &&
           mn <= UINTPTR_MAX - m && disjoint(r, rn, v, wn) && disjoint(r, rn, m, mn) &&
           disjoint(v, wn, m, mn);
}

unsigned scale(const Byte *r, size_t g) {
    return g < 4 ? r[4 + g] & 63 : (r[8 + g] & 15) | ((r[g] >> 6) << 4);
}
unsigned minimum(const Byte *r, size_t g) {
    return g < 4 ? r[8 + g] & 63 : (r[8 + g] >> 4) | ((r[4 + g] >> 6) << 4);
}
unsigned digit(const Byte *r, size_t g, size_t col) {
    return ((r[48 + g / 2 * width + col] >> (4 * (g % 2))) & 15)
           | (((r[16 + col] >> g) & 1) << 4);
}
size_t panel(size_t tile, size_t digit_plane, size_t g, size_t groups) {
    return ((tile * 2 + digit_plane) * groups + g) * panel_bytes;
}
}

extern "C" int k2rt46b_pack_q5k_radix4(uint32_t k, uint32_t n, const void *raw, size_t rn,
                                      void *w, size_t wn, void *meta, size_t mn) {
    if (!valid(k, n, raw, rn, w, wn, meta, mn)) return -1;
    const auto *in = static_cast<const Byte *>(raw);
    for (size_t i = 0; i < rn; i += raw_block)
        if (!finite_half(rd(in + i)) || !finite_half(rd(in + i + 2))) return -1;
    auto *weight = static_cast<Byte *>(w);
    auto *m = static_cast<Byte *>(meta);
    const size_t blocks = k / 256, groups = blocks * 8;
    const size_t scales = n * groups * 2, factors = n * blocks * 2;
    for (size_t row = 0; row < n; ++row) {
        const size_t tile = row / width, lane = row % width;
        for (size_t b = 0; b < blocks; ++b) {
            const auto *r = in + (row * blocks + b) * raw_block;
            const size_t fi = ((tile * blocks + b) * width + lane) * 2;
            wr(m + 2 * scales + fi, rd(r));
            wr(m + 2 * scales + factors + fi, rd(r + 2));
            for (size_t g = 0; g < 8; ++g) {
                const size_t group = b * 8 + g;
                const size_t si = ((tile * groups + group) * width + lane) * 2;
                wr(m + si, integer_half(scale(r, g)));
                wr(m + scales + si, integer_half(minimum(r, g)));
                auto *hi = weight + panel(tile, 0, group, groups) + lane;
                auto *lo = weight + panel(tile, 1, group, groups) + lane;
                for (size_t pair = 0; pair < 16; ++pair) {
                    const unsigned a = digit(r, g, 2 * pair), z = digit(r, g, 2 * pair + 1);
                    hi[pair * width] = static_cast<Byte>((a >> 2) | ((z >> 2) << 4));
                    lo[pair * width] = static_cast<Byte>((a & 3) | ((z & 3) << 4));
                }
            }
        }
    }
    return 0;
}

extern "C" int k2rt46b_unpack_q5k_radix4(uint32_t k, uint32_t n, const void *w, size_t wn,
                                        const void *meta, size_t mn, void *raw, size_t rn) {
    if (!valid(k, n, raw, rn, w, wn, meta, mn)) return -1;
    const auto *weight = static_cast<const Byte *>(w);
    const auto *m = static_cast<const Byte *>(meta);
    const size_t blocks = k / 256, groups = blocks * 8;
    const size_t scales = n * groups * 2, factors = n * blocks * 2;
    for (size_t i = 0; i < 2 * scales; i += 2)
        if (!canonical_int(rd(m + i))) return -1;
    for (size_t i = 2 * scales; i < mn; i += 2)
        if (!finite_half(rd(m + i))) return -1;
    const size_t digit_bytes = groups * panel_bytes;
    for (size_t offset = 0; offset < wn; offset += 2 * digit_bytes) {
        for (size_t j = 0; j < digit_bytes; ++j)
            if ((weight[offset + j] & 0x88) || (weight[offset + digit_bytes + j] & 0xcc))
                return -1;
    }
    auto *out = static_cast<Byte *>(raw);
    for (size_t row = 0; row < n; ++row) {
        const size_t tile = row / width, lane = row % width;
        for (size_t b = 0; b < blocks; ++b) {
            auto *r = out + (row * blocks + b) * raw_block;
            const size_t fi = ((tile * blocks + b) * width + lane) * 2;
            wr(r, rd(m + 2 * scales + fi));
            wr(r + 2, rd(m + 2 * scales + factors + fi));
            std::array<unsigned, 8> sc{}, mi{};
            for (size_t g = 0; g < 8; ++g) {
                const size_t group = b * 8 + g;
                const size_t si = ((tile * groups + group) * width + lane) * 2;
                sc[g] = decode[rd(m + si)];
                mi[g] = decode[rd(m + scales + si)];
                const auto *hi = weight + panel(tile, 0, group, groups) + lane;
                const auto *lo = weight + panel(tile, 1, group, groups) + lane;
                const unsigned shift = (g % 2) * 4;
                for (size_t col = 0; col < width; ++col) {
                    const unsigned nibble = (col % 2) * 4;
                    const unsigned q = (((hi[col / 2 * width] >> nibble) & 7) << 2)
                                      | ((lo[col / 2 * width] >> nibble) & 3);
                    Byte &lower = r[48 + g / 2 * width + col];
                    const auto low_bits = static_cast<Byte>((q & 15) << shift);
                    lower = shift ? static_cast<Byte>(lower | low_bits) : low_bits;
                    Byte &upper = r[16 + col];
                    const auto high_bit = static_cast<Byte>((q >> 4) << g);
                    upper = g ? static_cast<Byte>(upper | high_bit) : high_bit;
                }
            }
            for (size_t g = 0; g < 4; ++g) {
                r[4 + g] = static_cast<Byte>(sc[g] | ((sc[g + 4] >> 4) << 6));
                r[8 + g] = static_cast<Byte>(mi[g] | ((mi[g + 4] >> 4) << 6));
                r[12 + g] = static_cast<Byte>((sc[g + 4] & 15) | ((mi[g + 4] & 15) << 4));
            }
        }
    }
    return 0;
}
