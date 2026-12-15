// SPDX-License-Identifier: Apache-2.0
#include "id18r.h"
#include <cstdint>
#include <cstring>

namespace {
using byte = std::uint8_t;
constexpr size_t block_bytes = 82;
constexpr size_t tile_bytes = 32 * 72;

bool separate(const void *a, size_t na, const void *b, size_t nb) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    if (!x || !y || x > UINTPTR_MAX - na || y > UINTPTR_MAX - nb) return false;
    return x + na <= y || y + nb <= x;
}

bool valid(const byte *src, size_t bytes) {
    if (!src || bytes == 0 || bytes % block_bytes) return false;
    for (size_t i = 0; i < bytes; i += block_bytes)
        if ((src[i + 1] & 0x7c) == 0x7c) return false;
    return true;
}

// One packet encodes two adjacent rows, eight grid indices and signs per row.
// Both halves of a paired projection share a single trailing scale area.
void convert(const byte *src, byte *dst, unsigned blocks, unsigned rows,
             unsigned first, unsigned total) {
    byte *scales = dst + total * blocks * 72;
    for (unsigned row = 0; row < rows; ++row) {
        const unsigned col = row & 31;
        for (unsigned b = 0; b < blocks; ++b, src += block_bytes) {
            unsigned tile = ((first + row) / 32) * blocks + b;
            byte *meta = scales + tile * 320;
            std::memcpy(meta + 2 * col, src, 2);
            for (unsigned j = 0; j < 8; ++j) meta[64 + 32 * j + col] = src[74 + j];
            for (unsigned g = 0; g < 4; ++g) {
                byte *p = dst + tile * tile_bytes + (g * 16 + col / 2) * 36;
                std::memcpy(p + 20 + (col & 1) * 8, src + 34 + 8 * g, 8);
                for (unsigned pair = 0; pair < 2; ++pair) {
                    const unsigned j = 2 * g + pair;
                    const unsigned hi = src[66 + j];
                    std::uint64_t word = 0;
                    for (unsigned a = 0; a < 4; ++a) {
                        const unsigned id = src[2 + j * 4 + a] | (((hi >> (2 * a)) & 3u) << 8);
                        word |= std::uint64_t(id) << (10 * a);
                    }
                    byte *field = p + (col & 1) * 10 + pair * 5;
                    for (unsigned i = 0; i < 5; ++i) field[i] = byte(word >> (8 * i));
                }
            }
        }
    }
}
}

extern "C" int k2rt_iq2s_id18r_pack(const uint8_t *src, size_t bytes, uint32_t k, uint32_t n,
                                     uint8_t *dst, size_t capacity) {
    if (!((k == 2048 && (n == 512 || n == 1024)) || (k == 512 && n == 2048)) ||
        bytes != size_t(k / 256) * n * block_bytes || capacity != bytes ||
        !separate(src, bytes, dst, capacity) || !valid(src, bytes)) return -1;
    convert(src, dst, k / 256, n, 0, n);
    return 0;
}

extern "C" int k2rt_iq2s_id18r_pair(const uint8_t *gate, size_t ng, const uint8_t *up, size_t nu,
                                     uint8_t *dst, size_t capacity) {
    if (ng != 335872 || nu != ng || capacity != ng + nu ||
        !separate(gate, ng, dst, capacity) || !separate(up, nu, dst, capacity) ||
        !valid(gate, ng) || !valid(up, nu)) return -1;
    convert(gate, dst, 8, 512, 0, 1024);
    convert(up, dst, 8, 512, 512, 1024);
    return 0;
}

extern "C" int k2rt_iq2s_id18r_rom(const uint8_t *grid, size_t bytes,
                                    uint8_t *dst, size_t capacity) {
    if (bytes != 2048 || capacity != 8256 || !separate(grid, bytes, dst, capacity)) return -1;
    // Each pair must be one of the three symbols in the admitted compact IQ2_S grid.
    for (size_t i = 0; i < bytes; ++i)
        if ((grid[i] & (grid[i] >> 1)) & 0x55) return -1;
    constexpr uint8_t levels[] = {8,25,43};
    for (size_t i = 0; i < bytes; ++i)
        for (unsigned j = 0; j < 4; ++j) dst[4 * i + j] = levels[(grid[i] >> (2 * j)) & 3];
    for (unsigned i = 0; i < 64; ++i)
        dst[8192 + i] = ((i >> 2) >> (i & 3)) & 1 ? 255 : 0;
    return 0;
}
